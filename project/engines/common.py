from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone

import torch
import torch.nn.functional as F
from torch.optim import AdamW

from project.data.synthetic_tokens import SyntheticTokenGenerator
from project.models.gpt import GPTModel
from project.utils.config import ModelConfig
from project.utils.logger import persist_run_artifacts
from project.utils.memory import get_peak_memory_stats_mb, reset_peak_memory_stats, synchronize_if_needed
from project.utils.metrics import count_model_parameters
from project.utils.seed import set_seed


@dataclass
class BenchmarkSettings:
    config_name: str
    batch_size: int
    warmup_steps: int
    measure_steps: int
    lr: float
    seed: int
    out_dir: str
    grad_accum_steps: int = 1
    compile_model: bool = False
    device: str = "auto"


def resolve_device(device_arg: str) -> torch.device:
    if device_arg != "auto":
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def run_benchmark(
    *,
    model_config: ModelConfig,
    settings: BenchmarkSettings,
    mode: str,
    use_amp: bool,
    use_activation_checkpointing: bool,
) -> dict:
    device = resolve_device(settings.device)
    set_seed(settings.seed)

    model = GPTModel(model_config)
    model.enable_activation_checkpointing(use_activation_checkpointing)
    model.to(device)
    model.train()

    if settings.compile_model and hasattr(torch, "compile"):
        model = torch.compile(model)

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and device.type == "cuda")
    optimizer = AdamW(model.parameters(), lr=settings.lr)
    generator = SyntheticTokenGenerator(
        vocab_size=model_config.vocab_size,
        seq_len=model_config.seq_len,
        batch_size=settings.batch_size,
        seed=settings.seed,
        device=str(device),
    )
    parameter_count, trainable_parameter_count = count_model_parameters(model)
    step_records: list[dict] = []
    oom = False

    def run_iteration(record_step: bool, step_index: int | None = None) -> float:
        optimizer.zero_grad(set_to_none=True)
        synchronize_if_needed(device)
        start = time.perf_counter()
        last_loss = None

        for _ in range(settings.grad_accum_steps):
            inputs, targets = generator.next_batch()
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp and device.type == "cuda"):
                logits = model(inputs)
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    targets.reshape(-1),
                    ignore_index=-100,
                )
                loss = loss / settings.grad_accum_steps
            last_loss = float(loss.detach().item() * settings.grad_accum_steps)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()

        if scaler.is_enabled():
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        synchronize_if_needed(device)
        elapsed = time.perf_counter() - start

        if record_step and step_index is not None and last_loss is not None:
            step_records.append(
                {
                    "step": step_index,
                    "iteration_time_s": elapsed,
                    "loss": last_loss,
                }
            )
        return elapsed

    try:
        for _ in range(settings.warmup_steps):
            run_iteration(record_step=False)

        reset_peak_memory_stats(device)
        total_elapsed = 0.0
        for step_index in range(1, settings.measure_steps + 1):
            total_elapsed += run_iteration(record_step=True, step_index=step_index)
    except RuntimeError as exc:
        if "out of memory" not in str(exc).lower():
            raise
        oom = True
        if device.type == "cuda":
            torch.cuda.empty_cache()
        total_elapsed = sum(record["iteration_time_s"] for record in step_records)

    peak_allocated_mb, peak_reserved_mb = get_peak_memory_stats_mb(device)
    measured_steps = len(step_records)
    total_tokens = measured_steps * settings.batch_size * model_config.seq_len * settings.grad_accum_steps
    average_iteration_time = total_elapsed / measured_steps if measured_steps else 0.0
    throughput = total_tokens / total_elapsed if total_elapsed > 0 else 0.0

    summary = {
        "run_id": uuid.uuid4().hex[:12],
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "config_name": settings.config_name,
        "batch_size": settings.batch_size,
        "seq_len": model_config.seq_len,
        "parameter_count": parameter_count,
        "trainable_parameter_count": trainable_parameter_count,
        "peak_gpu_memory_allocated_mb": round(peak_allocated_mb, 3),
        "peak_gpu_memory_reserved_mb": round(peak_reserved_mb, 3),
        "average_iteration_time_s": average_iteration_time,
        "throughput_tokens_per_sec": throughput,
        "warmup_steps": settings.warmup_steps,
        "measured_steps": measured_steps,
        "oom": oom,
        "device": str(device),
    }
    persist_run_artifacts(summary=summary, step_records=step_records, out_dir=settings.out_dir)
    return summary
