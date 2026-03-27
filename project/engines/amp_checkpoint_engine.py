from project.engines.common import BenchmarkSettings, run_benchmark
from project.utils.config import ModelConfig


def run(model_config: ModelConfig, settings: BenchmarkSettings) -> dict:
    return run_benchmark(
        model_config=model_config,
        settings=settings,
        mode="amp_checkpoint",
        use_amp=True,
        use_activation_checkpointing=True,
    )
