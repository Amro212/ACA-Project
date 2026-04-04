# ENGG4540 Project 13 Local Benchmark

Single-GPU benchmark project for testing GPT-style training on a local machine. It measures real memory and performance tradeoffs on one GPU.

## Hardware Target

- Local development machine
- NVIDIA RTX 3060 12GB
- Single GPU only

## Features

- GPT-style model in PyTorch
- Synthetic token batches with fixed seeds
- Benchmark modes:
  - `baseline`
  - `amp`
  - `checkpoint`
  - `amp_checkpoint`
- JSON and CSV logging
- Batch-size sweep with OOM stop
- Plot generation for memory, time, and max batch size

## Setup

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run a Benchmark

```powershell
.\.venv\Scripts\python.exe train.py --config small --mode baseline --batch-size 4 --warmup-steps 10 --measure-steps 30 --lr 0.001 --seed 1 --out-dir results
```

Use `--mode` to switch between `amp`, `checkpoint`, and `amp_checkpoint`.

CPU test:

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

## Output Files

- `results/raw/`: run JSON files, step CSV files, sweep summaries
- `results/aggregate.csv`: one row per run
- `results/plots/`: comparison charts
