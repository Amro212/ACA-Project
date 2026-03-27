from project.engines.common import BenchmarkSettings, run_benchmark
from project.utils.config import ModelConfig


def run(model_config: ModelConfig, settings: BenchmarkSettings) -> dict:
    return run_benchmark(
        model_config=model_config,
        settings=settings,
        mode="checkpoint",
        use_amp=False,
        use_activation_checkpointing=True,
    )
