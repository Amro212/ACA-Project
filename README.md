# Transformer Training Optimization Benchmark

![Mode comparison overview](test2_3/plots/mode_comparison_overview.png)

Single-GPU benchmark comparing four training setups on a GPT-style model: baseline PyTorch, AMP, gradient checkpointing, and AMP plus checkpointing. Each mode gets a batch-size sweep until OOM so we can compare VRAM use, step time, throughput, and max batch.

Runs use the `large` config (~135M params, seq len 512) on an RTX 3060 12GB. Raw numbers live in `test2_3/`; charts come from `plot_results.py`.

## Key Results

At each mode's max successful batch before OOM:

| Mode | Max batch | Peak VRAM (MB) | Avg iteration time (s) | Throughput (tokens/s) |
|------|-----------|----------------|------------------------|------------------------|
| Baseline | 24 | 15,244 | 5.05 | 2,434 |
| AMP | 36 | 15,126 | 4.43 | 4,163 |
| Checkpointing | 56 | 16,764 | 10.08 | 2,845 |
| AMP + Checkpointing | 64 | 14,928 | 3.76 | 8,710 |

AMP plus checkpointing got the biggest batch (64 vs 24 baseline) and the best throughput. Checkpointing alone helps batch size but slows each step. AMP alone is faster but hits the memory wall sooner.

## Metrics

| Metric | What it is |
|--------|------------|
| Peak VRAM | Max GPU memory allocated during measured steps (`torch.cuda.max_memory_allocated`) |
| Iteration time | Average seconds per training step after warmup |
| Throughput | `batch_size * seq_len / iteration_time` |
| Max batch size | Largest batch that finished the sweep without OOM |

## Charts

![Mode comparison overview](test2_3/plots/mode_comparison_overview.png)

![Peak memory comparison](test2_3/plots/memory_comparison.png)

![Iteration time comparison](test2_3/plots/iteration_time_comparison.png)

![Max batch size comparison](test2_3/plots/max_batch_size_comparison.png)

## What I Learned

- AMP was the simplest change and gave a clear speed/memory bump with almost no code changes.
- Checkpointing saves memory by recomputing activations on backward, so steps take longer.
- Using both together was the best result on this 12GB card: bigger batches and higher throughput.
- Sweeping batch size until OOM matters. A single batch size misses where each mode actually tops out.

## Repository Structure

```text
ACA-Project/
├── train.py
├── plot_results.py
├── plot_scaling_results.py
├── requirements.txt
├── requirements-gpu.txt
├── configs/                  small, medium, large yaml configs
├── project/
│   ├── engines/              baseline, amp, checkpoint, amp_checkpoint
│   ├── models/gpt.py
│   ├── data/synthetic_tokens.py
│   ├── experiments/sweep_batch_size.py
│   └── utils/
└── test2_3/
    ├── aggregate.csv
    ├── raw/
    └── plots/
```

## Setup

CPU / macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch pandas matplotlib PyYAML pytest
```

NVIDIA GPU:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-gpu.txt
```

Windows: use `.\.venv\Scripts\Activate.ps1` instead of `source`.

## Run a Benchmark

```bash
python train.py --config large --mode baseline --batch-size 8 --warmup-steps 3 --measure-steps 5 --lr 0.001 --seed 1 --out-dir results
```

Modes: `baseline`, `amp`, `checkpoint`, `amp_checkpoint`.

CPU smoke test:

```bash
python train.py --config small --mode baseline --batch-size 2 --warmup-steps 1 --measure-steps 1 --lr 0.001 --seed 1 --out-dir results --device cpu
```

## Sweep Batch Sizes

```bash
python project/experiments/sweep_batch_size.py --config large --mode amp_checkpoint --batch-sizes 32 40 48 56 64 --warmup-steps 3 --measure-steps 5 --lr 0.001 --seed 1 --out-dir results
```

Stops at first OOM. Largest successful batch goes in `results/raw/sweep_*.json`.

## Plots

```bash
python plot_results.py --results-dir test2_3
```

Writes to `test2_3/plots/` (or `<results-dir>/plots/` for new runs).

## Output

- `results/raw/` run JSON, step CSV, sweep summaries
- `results/aggregate.csv` one row per run
- `results/plots/` same chart layout as `test2_3/plots/`
