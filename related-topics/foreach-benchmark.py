"""在单张 CUDA GPU 上比较 AdamW 实现；结果输出为 JSON。"""

import argparse
import gc
import hashlib
import json
import platform
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import torch


MODES = {
    "for-loop": {"foreach": False, "fused": False},
    "foreach": {"foreach": True, "fused": False},
    "fused": {"foreach": False, "fused": True},
}


def gpu_snapshot():
    return subprocess.check_output([
        "nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,"
        "utilization.gpu,temperature.gpu,power.draw", "--format=csv",
    ], text=True).strip()


def make_case(case, mode, device):
    # 每次重建相同初始状态，随机数生成不计入计时区间。
    torch.manual_seed(0)
    if case == "training-step":
        model = torch.nn.Sequential(
            torch.nn.Linear(4096, 4096, device=device), torch.nn.GELU(),
            torch.nn.Linear(4096, 4096, device=device),
        )
        params = list(model.parameters())
        torch.manual_seed(1)
        inputs = torch.randn(8, 4096, device=device)
    else:
        count, size = (256, 65536) if case == "many-small" else (4, 4194304)
        params = [torch.nn.Parameter(torch.randn(size, device=device)) for _ in range(count)]
        torch.manual_seed(1)
        for param in params:
            param.grad = torch.randn_like(param)
    optimizer = torch.optim.AdamW(params, lr=3e-4, **MODES[mode])

    def step():
        if case == "training-step":
            optimizer.zero_grad(set_to_none=True)
            loss = model(inputs).square().mean()
            loss.backward()
            optimizer.step()
            return loss.detach()
        optimizer.step()  # 固定合成梯度，隔离优化器更新耗时。
        return None

    return params, optimizer, step


def measure(case, mode, args, device):
    gc.collect()
    torch.cuda.empty_cache()
    before = gpu_snapshot()
    params, optimizer, step = make_case(case, mode, device)
    for _ in range(args.warmup):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for _ in range(args.steps):
        step()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return {
        "case": case, "mode": mode,
        "tensor_count": len(params), "numel": sum(p.numel() for p in params),
        "ms_per_iteration": elapsed * 1000 / args.steps,
        "peak_alloc_mib": torch.cuda.max_memory_allocated() / 2**20,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        "gpu_before": before, "gpu_after": gpu_snapshot(),
    }


def numerical_state(case, mode, steps, device):
    params, optimizer, step = make_case(case, mode, device)
    loss = None
    for _ in range(steps):
        loss = step()
    torch.cuda.synchronize()
    values = {}
    for i, param in enumerate(params):
        values[f"parameter/{i}"] = param.detach().cpu().clone()
        for key, val in optimizer.state[param].items():
            if isinstance(val, torch.Tensor):
                values[f"optimizer/{i}/{key}"] = val.detach().cpu().clone()
    if loss is not None:
        values["loss"] = loss.cpu().clone()
    return values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--allow-legacy", action="store_true", help="允许缺少 torch.foreach 的版本，仅测试优化器路径")
    args = parser.parse_args()
    if min(args.warmup, args.steps, args.repeats) < 1:
        parser.error("warmup、steps、repeats 必须为正整数")
    if not torch.cuda.is_available():
        raise RuntimeError("需要可用的 CUDA GPU")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
        "python": platform.python_version(), "platform": platform.platform(),
        "gpu": torch.cuda.get_device_name(), "gpu_initial": gpu_snapshot(),
        "dtype": "float32", "tf32": False, "compile": False,
        "config": vars(args), "samples": [], "numerical": [],
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }

    def save():
        output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    # 验证本文公共 API，不能把私有接口的成功当成公共入口成功。
    if hasattr(torch, "foreach"):
        tensors = [torch.ones(2, device=device), torch.ones(3, device=device)]
        actual = torch.foreach.add(tensors, 2)
        for x in actual:
            torch.testing.assert_close(x, torch.full_like(x, 3))
        torch.foreach.mul_(tensors, 3)
        for x in tensors:
            torch.testing.assert_close(x, torch.full_like(x, 3))
        del tensors, actual, x
        result["public_foreach_smoke"] = "passed"
    elif args.allow_legacy:
        result["public_foreach_smoke"] = "unavailable; optimizer paths tested only"
    else:
        raise RuntimeError("当前版本没有 torch.foreach 公共入口；旧版本需显式传 --allow-legacy")
    save()
    cases = ("many-small", "few-large", "training-step")
    modes = list(MODES)
    # 轮换测试顺序，避免所有 fused 都在最后测量。
    for repeat in range(args.repeats):
        order = modes[repeat % 3:] + modes[:repeat % 3]
        for case in cases:
            for mode in order:
                sample = measure(case, mode, args, device)
                sample["repeat"] = repeat
                result["samples"].append(sample)
                save()
                print(json.dumps(sample), flush=True)
    for case in cases:
        baseline = numerical_state(case, "for-loop", 5, device)
        for mode in ("foreach", "fused"):
            candidate = numerical_state(case, mode, 5, device)
            max_abs = 0.0
            for key in baseline:
                torch.testing.assert_close(candidate[key], baseline[key], rtol=1e-4, atol=1e-6)
                max_abs = max(max_abs, (candidate[key] - baseline[key]).abs().max().item())
            result["numerical"].append({
                "case": case, "mode": mode, "steps": 5,
                "rtol": 1e-4, "atol": 1e-6, "max_abs": max_abs, "status": "passed",
            })
            save()
            del candidate
        del baseline
    result["summary"] = []
    for case in cases:
        for mode in modes:
            selected = [s for s in result["samples"] if s["case"] == case and s["mode"] == mode]
            times = [s["ms_per_iteration"] for s in selected]
            result["summary"].append({
                "case": case, "mode": mode, "median_ms": statistics.median(times),
                "min_ms": min(times), "max_ms": max(times),
                "peak_alloc_mib": max(s["peak_alloc_mib"] for s in selected),
            })
    result["finished_at"] = datetime.now(timezone.utc).isoformat()
    result["status"] = "completed"
    save()
    print(json.dumps(result["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
