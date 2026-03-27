import torch


class SyntheticTokenGenerator:
    def __init__(
        self,
        vocab_size: int,
        seq_len: int,
        batch_size: int,
        seed: int,
        device: str = "cpu",
    ) -> None:
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.device = device
        self.generator = torch.Generator(device="cpu")
        self.generator.manual_seed(seed)

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        inputs = torch.randint(
            low=0,
            high=self.vocab_size,
            size=(self.batch_size, self.seq_len),
            generator=self.generator,
            device="cpu",
            dtype=torch.long,
        )
        targets = torch.full_like(inputs, fill_value=-100)
        targets[:, :-1] = inputs[:, 1:]
        return inputs.to(self.device), targets.to(self.device)
