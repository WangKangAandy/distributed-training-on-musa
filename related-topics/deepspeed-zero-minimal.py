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
    parser.add_argument("--offload_device", choices=("none", "cpu", "nvme"), default="none")
    parser.add_argument("--nvme_path", default="")
    parser.add_argument("--enable_qwz", action="store_true")
    parser.add_argument("--enable_hpz", action="store_true")
    parser.add_argument("--enable_qgz", action="store_true")
    parser.add_argument("--hpz_partition_size", type=int, default=1)
    args = parser.parse_args()
    if args.local_rank >= 0:
        os.environ["LOCAL_RANK"] = str(args.local_rank)
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)  # 绑定启动器分配的本机 GPU
    deepspeed.init_distributed(dist_backend="nccl")

    zero_config = {"stage": args.zero_stage}
    if args.offload_device != "none":
        zero_config["offload_optimizer"] = {
            "device": args.offload_device,
            "pin_memory": args.offload_device == "cpu",
        }
    if args.offload_device == "nvme":
        if args.zero_stage != 3 or not args.nvme_path:
            raise ValueError("NVMe 卸载需要 --zero_stage 3 和 --nvme_path")
        zero_config["offload_param"] = {
            "device": "nvme",
            "nvme_path": args.nvme_path,
            "buffer_count": 5,
            "buffer_size": 100_000_000,
        }
    if args.enable_qwz or args.enable_hpz or args.enable_qgz:
        if args.zero_stage != 3:
            raise ValueError("ZeRO++ 选项需要 --zero_stage 3")
        zero_config.update(
            {
                "zero_quantized_weights": args.enable_qwz,
                "zero_hpz_partition_size": args.hpz_partition_size if args.enable_hpz else 1,
                "zero_quantized_gradients": args.enable_qgz,
            }
        )

    config = {
        "train_micro_batch_size_per_gpu": 8,
        "gradient_accumulation_steps": 1,
        "optimizer": {"type": "AdamW", "params": {"lr": 1e-4}},
        "fp16": {"enabled": True},
        "zero_optimization": zero_config,
    }
    model = TinyModel()
    # DeepSpeed Engine 接管模型、反向传播和优化器更新
    engine, _, _, _ = deepspeed.initialize(
        model=model,
        model_parameters=model.parameters(),
        config=config,
    )

    device = engine.device
    for step in range(10):
        # 每个 rank 生成自己的 micro-batch
        inputs = torch.randn(8, 1024, device=device)
        targets = torch.randn(8, device=device)
        loss = engine(inputs, targets)
        engine.backward(loss)
        engine.step()
        if engine.global_rank == 0:
            print(f"step={step + 1} loss={loss.item():.4f}")


if __name__ == "__main__":
    main()

