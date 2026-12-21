import argparse
import os

import deepspeed
import torch


class TinyModel(torch.nn.Module):
    def __init__(self, hidden_size=1024):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(hidden_size, hidden_size),
            torch.nn.GELU(),
            torch.nn.Linear(hidden_size, 1),
        )

    def forward(self, inputs, targets):
        predictions = self.net(inputs).squeeze(-1)
        return torch.nn.functional.mse_loss(predictions, targets)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--zero_stage", type=int, default=2, choices=(1, 2, 3))
    parser.add_argument("--local_rank", "--local-rank", type=int, default=-1)
    args = parser.parse_args()
    if args.local_rank >= 0:
        os.environ["LOCAL_RANK"] = str(args.local_rank)
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    deepspeed.init_distributed(dist_backend="nccl")

    config = {
        "train_micro_batch_size_per_gpu": 8,
        "gradient_accumulation_steps": 1,
        "optimizer": {"type": "AdamW", "params": {"lr": 1e-4}},
        "fp16": {"enabled": True},
        "zero_optimization": {"stage": args.zero_stage},
    }
    model = TinyModel()
    engine, _, _, _ = deepspeed.initialize(
        model=model,
        model_parameters=model.parameters(),
        config=config,
    )

    device = engine.device
    for step in range(10):
        inputs = torch.randn(8, 1024, device=device)
        targets = torch.randn(8, device=device)
        loss = engine(inputs, targets)
        engine.backward(loss)
        engine.step()
        if engine.global_rank == 0:
            print(f"step={step + 1} loss={loss.item():.4f}")


if __name__ == "__main__":
    main()

