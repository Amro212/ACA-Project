# ENGG4540 Project 13 Local Benchmark

This repository is the first usable single-GPU local adaptation of the Project 13 direction. It does not try to fake distributed FSDP results. Instead, it measures honest memory and performance tradeoffs on one GPU using a configurable GPT-style model, synthetic token data, and report-ready metrics.

## Hardware Assumption

- Local development machine
- NVIDIA RTX 3060 12GB target
- Single GPU only for this batch

## What It Includes

- Configurable GPT-style causal LM in pure PyTorch
- Synthetic random token batches with deterministic seeds
- Four experiment modes:
  - `baseline`
  - `amp`
  - `checkpoint`
  - `amp_checkpoint`
- Structured JSON and CSV result logging
- Batch-size sweep utility that stops on OOM
- Plot generation for memory, iteration time, and max batch size comparisons

## Setup

Create and activate `.venv`, then install dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run A Benchmark

```powershell
.\.venv\Scripts\python.exe train.py --config small --mode baseline --batch-size 4 --warmup-steps 10 --measure-steps 30 --lr 0.001 --seed 1 --out-dir results
```

Run the other modes the same way by changing `--mode` to `amp`, `checkpoint`, or `amp_checkpoint`.

For CPU smoke testing:

```powershell
.\.venv\Scripts\python.exe train.py --config small --mode baseline --batch-size 2 --warmup-steps 1 --measure-steps 1 --lr 0.001 --seed 1 --out-dir results --device cpu
```

## Sweep Batch Sizes

```powershell
.\.venv\Scripts\python.exe project\experiments\sweep_batch_size.py --config small --mode baseline --batch-sizes 1 2 4 8 16 --warmup-steps 2 --measure-steps 5 --lr 0.001 --seed 1 --out-dir results
```

## Generate Plots

```powershell
.\.venv\Scripts\python.exe plot_results.py --results-dir results
```

## Saved Outputs

`results/raw/` contains per-run JSON files, per-step CSV files, and sweep summaries.

`results/aggregate.csv` contains one row per benchmark run with:

- run ID and timestamp
- mode and config name
- batch size and sequence length
- total and trainable parameter counts
- peak GPU memory allocated and reserved
- average iteration time
- throughput in tokens per second
- warmup and measured step counts
- OOM status

`results/plots/` contains:

- `memory_comparison.png`
- `iteration_time_comparison.png`
- `max_batch_size_comparison.png`

## Notes

This batch is intentionally a single-GPU local benchmark framework. It preserves the project's memory-efficiency focus while avoiding false claims about multi-GPU DDP or FSDP scaling.
