# PyTorch 性能优化：用 foreach 减少多张量运算的调度开销

在本文的 AdamW 实验中，我们保持参数总量不变，把逐个更新张量的循环换成 foreach。对于 256 个小张量，单步更新耗时从 17.72 ms 降到 5.58 ms；对于 4 个大张量，耗时却从 3.63 ms 增到 5.54 ms。为什么同一种优化会带来相反的结果？

理解这个差异，关键在于区分调度算子的开销和执行计算的耗时。我们先用一个加法示例看 foreach 如何减少调度开销，再回到 AdamW，比较三种实现对更新速度、显存占用和完整训练步耗时的影响。

## 1. Foreach 解决什么问题

假设两个形状不同的 Tensor 需要分别加 2。普通写法逐个调用算子，foreach 则把 Tensor 列表作为一个整体提交：

```python
import torch

tensors = [torch.ones(2), torch.ones(3)]
loop_result = [tensor + 2 for tensor in tensors]
foreach_result = torch.foreach.add(tensors, 2)  # 批量执行相同加法

for left, right in zip(loop_result, foreach_result):
    torch.testing.assert_close(left, right)
```

`torch.foreach.add` 返回一组新结果，原输入保持不变。带下划线的 `add_` 原地更新输入，等价于对每个 Tensor 调用 `tensor.add_(2)`：

```python
torch.foreach.add_(tensors, 2)  # 将两个输入原地更新为 3
torch.foreach.mul_(tensors, 3)  # 再将它们原地乘以 3
```

列表内的两个 Tensor 可以有不同形状，foreach 在每个列表位置分别执行相同操作。

## 2. TensorList 如何进入批量执行路径

TensorList 可以理解为一组 Tensor，使用时传入普通 Python 列表即可。foreach 以这组 Tensor 为单位提交操作。输入满足后端要求时，PyTorch 使用加速的 Multi-Tensor 实现；否则使用语义等价的逐 Tensor 回退路径。kernel 是设备执行的计算程序；实际启动数量由操作、设备、dtype、张量布局和后端实现决定，单次 foreach 调用不保证对应单个 kernel。

在 CUDA 上，常见条件包括 Tensor 位于同一设备，是 strided、稠密且不重叠的 Tensor，以及多个输入列表中对应位置的 Tensor 具有兼容的 dtype、尺寸和 stride。这里的“对应位置”指例如 `inputs[i]` 与 `other[i]`，不是要求列表中的所有 Tensor 都同形状。[官方执行条件说明](https://docs.pytorch.org/docs/stable/foreach.html)

## 3. 常见 foreach 操作

| API | 作用 |
| --- | --- |
| `torch.foreach.add` / `add_` | 批量加法 |
| `torch.foreach.sub` / `sub_` | 批量减法 |
| `torch.foreach.mul` / `mul_` | 批量乘法 |
| `torch.foreach.div` / `div_` | 批量除法 |
| `torch.foreach.sqrt` / `sqrt_` | 批量开平方 |
| `torch.foreach.norm` | 批量计算范数 |
| `torch.foreach.addcdiv` / `addcdiv_` | 批量执行 addcdiv |
| `torch.foreach.addcmul` / `addcmul_` | 批量执行 addcmul |
| `torch.foreach.zero_` | 批量清零 |

完整支持列表和参数组合以当前版本的[官方 foreach 参考](https://docs.pytorch.org/docs/stable/foreach.html)为准。TensorList 和 ScalarList 需要非空，并且对应列表长度一致；公开接口也不覆盖普通 Tensor 算子的所有 `out=` 形式。

### 3.1 公共 Beta API 与旧私有接口

PyTorch 2.15 文档将 `torch.foreach` 标为公共 Beta API，签名可能随反馈调整。已有的私有拼写保留以兼容旧代码，两种拼写使用相同的底层 ATen 操作：

```python
torch._foreach_add_(tensors, 1)  # 旧私有拼写
torch.foreach.add_(tensors, 1)   # 公共 Beta 拼写
```

这是两种替代写法，选择其中一行执行即可。公共接口还规范了参数命名及位置参数、关键字参数的边界，迁移时应核对具体签名。[官方迁移说明](https://docs.pytorch.org/docs/stable/foreach.html#migrating-from-the-private-api)

## 4. 为什么优化器适合 foreach

AdamW 为参与更新的参数维护一阶动量和二阶动量，并使用反向计算得到的梯度。一次 `optimizer.step()` 通常包含：

1. 对参数执行 decoupled weight decay。
2. 更新一阶动量。
3. 更新二阶动量。
4. 执行 bias correction、开平方、除法和参数更新。

这些阶段都要对很多参数 Tensor 重复执行相似的逐元素操作。优化器可以把同一阶段的参数放进 TensorList，使用 foreach 减少 Python 循环和调度。

下面是说明操作类型的概念代码，不是完整 AdamW 实现：

```python
with torch.no_grad():  # 参数更新不记录新的求导图
    torch.foreach.mul_(parameters, 1 - lr * weight_decay)
    torch.foreach.lerp_(exp_avgs, gradients, 1 - beta1)
    torch.foreach.mul_(exp_avg_sqs, beta2)
    torch.foreach.addcmul_(
        exp_avg_sqs, gradients, gradients, value=1 - beta2
    )
```

实际 AdamW 还需要处理步数、bias correction、参数组、`capturable` 和 `maximize` 等选项。应用代码通常配置官方优化器，而不是手写这些内部状态更新：

```python
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=3e-4,
    foreach=True,
)
```

AdamW 的 `foreach` 和 `fused` 一起决定实现路径：

| `foreach` | `fused` | 请求的实现 |
| --- | --- | --- |
| `False` | `False` | for-loop，逐 Tensor 更新 |
| `True` | `False` | foreach，批量更新 |
| `False` | `True` | fused，融合更新 |
| `None` | `None` | 由优化器选择默认路径 |

两者不能同时设为 `True`。单独设置 `foreach=False` 只是关闭 foreach；如果同时指定 `fused=True`，执行的是 fused。

在满足默认选择条件的 CUDA 原生 Tensor 参数上，未显式指定这两个选项时，AdamW 通常尝试 foreach。Tensor 子类、其他设备及特殊选项需要单独核对。[AdamW 参数说明](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html)

## 5. Foreach、fused 和 for-loop

### 5.1 For-loop

```text
参数 1 -> add -> mul -> sqrt -> update
参数 2 -> add -> mul -> sqrt -> update
参数 3 -> add -> mul -> sqrt -> update
```

每个 Tensor 都单独执行多个算子。它最直接，通常额外临时显存较少，但 Python 循环和 kernel launch 较多。

### 5.2 Foreach：水平批量化

```text
参数列表 -> Multi-Tensor add
参数列表 -> Multi-Tensor mul
参数列表 -> Multi-Tensor sqrt
参数列表 -> Multi-Tensor update
```

同一阶段的多个 Tensor 一起处理。它减少 Python 调度和部分 kernel launch，但中间结果可能同时存在，峰值显存可能高于 for-loop。

### 5.3 Fused：融合连续更新步骤

```text
参数列表 -> 一个融合更新路径
               weight decay
               一阶动量
               二阶动量
               bias correction
               参数更新
```

fused 将连续的更新步骤合并到更少的 kernel 中，从而减少中间结果读写。PyTorch 的 fused 优化器还可以同时使用多 Tensor 批量处理，因此能够兼具垂直和水平融合；这与同时开启两个配置开关是不同的概念。

三种路径的配置见第 4 节。foreach 和 fused 通常能降低 for-loop 的调度开销，实际收益仍取决于参数规模和设备实现。

| 实现 | 处理范围 | 计算步骤 | 额外显存 | 主要用途 |
| --- | --- | --- | --- | --- |
| for-loop | 一个 Tensor 一个 Tensor | 分步执行 | 通常较低 | 兼容性和显存优先 |
| foreach | 多个 Tensor | 仍可分多个阶段 | 可能较高 | 减少调度开销 |
| fused | 通常多个 Tensor | 多个阶段合并 | 取决于后端 | 优先优化更新速度 |

三种路径执行相同的 AdamW 更新公式，下一节用实测比较速度、显存与短程数值结果。

## 6. 测试脚本、实验结果与结论

以下实验在 Ubuntu 22.04／WSL2 的 RTX 4060 Ti 16GB 上完成，使用 PyTorch 2.10.0＋CUDA 12.6、FP32。

### 6.1 测试脚本

下面是生成本节数据的完整脚本，分别测试多个小 Tensor、少量大 Tensor 的优化器更新，以及两层 MLP 的完整训练步。三种实现使用相同初始参数和输入，输出时间、峰值分配显存和短程数值检查结果。脚本也单独保存在 [foreach-benchmark.py](foreach-benchmark.py)。

<details>
<summary>完整测试脚本（点击展开）</summary>

```python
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
```

</details>

本次在脚本目录执行以下命令；`--allow-legacy` 允许在没有公共 `torch.foreach` 入口的 2.10 环境中测试 AdamW 的三种实现：

```bash
python foreach-benchmark.py --allow-legacy --output results-210.json
```

### 6.2 相同参数量，不同 Tensor 数量

两组都包含 16,777,216 个参数元素（FP32 参数共 64 MiB），使用固定合成梯度，只测量 `optimizer.step()`，时间取三轮中位数：

| 参数组织 | for-loop，ms | foreach，ms | fused，ms |
| --- | --- | --- | --- |
| 256 个 Tensor，每个 65,536 元素 | 17.723 | 5.578 | 3.886 |
| 4 个 Tensor，每个 4,194,304 元素 | 3.632 | 5.536 | 2.093 |

多个小 Tensor 时，foreach 的更新速度约为 for-loop 的 **3.18 倍**；换成少量大 Tensor，foreach 的耗时反而是 for-loop 的 **1.52 倍**。总参数量相同，Tensor 的数量和大小仍会显著影响批量化收益。

### 6.3 完整训练步与显存

训练模型为两层 `Linear(4096,4096)`，中间使用 GELU，batch size 为 8。耗时仍取三轮中位数，包含前向、反向和更新，不含数据加载与检查点。

| 实现 | 训练步耗时，ms | peak_alloc，MiB |
| --- | --- | --- |
| for-loop | 12.438 | 657.52 |
| foreach | 12.411 | 657.53 |
| fused | 5.493 | 529.63 |

foreach 与 for-loop 的中位数仅差约 **0.2%**，小于轮间波动，没有显示出明确加速；fused 的速度约为 for-loop 的 **2.26 倍**，峰值分配显存也更低。

各表的 `peak_alloc` 是三轮测量中 PyTorch 分配显存的最大峰值，包含参数、梯度、优化器状态及临时张量。纯优化器实验的结果如下：

| 参数组织 | for-loop，MiB | foreach，MiB | fused，MiB |
| --- | --- | --- | --- |
| 256 个小 Tensor | 274.00 | 337.25 | 273.38 |
| 4 个大 Tensor | 321.25 | 337.25 | 273.25 |

### 6.4 结论

- **foreach 的收益取决于 Tensor 组织。** 多个小 Tensor 更容易从批量提交中获益，少量大 Tensor 不一定更快。
- **更新加速不等于训练同比加速。** 应同时观察完整训练步；本例的两层 MLP 只有 4 个参数 Tensor，foreach 与 for-loop 基本持平。
- **速度与显存一起比较。** foreach 在两组合成参数上的峰值分配显存更高；fused 在本次三种负载中最快，但该排序不代表所有模型、设备或版本。

两种优化路径均通过 5 次更新的参数、AdamW 状态和训练 loss 容差对照检查，支持本案例的短程数值一致性。

以上结论适用于本次单卡负载，不能直接外推到 PyTorch 2.15、MUSA 或分布式训练。

## 7. 参考资料

- [torch.foreach API](https://docs.pytorch.org/docs/stable/foreach.html)
- [AdamW 参数与实现说明](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html)
- [PyTorch 优化器概览](https://docs.pytorch.org/docs/stable/optim.html)
- [PyTorch 分布式训练](https://pytorch.org/tutorials/intermediate/ddp_tutorial.html)
