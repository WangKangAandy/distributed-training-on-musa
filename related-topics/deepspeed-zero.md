# DeepSpeed ZeRO：从状态分片到异构内存卸载

本文面向已经了解单卡训练、数据并行和 AdamW 基本概念的读者。读完后，你应能理解 DeepSpeed Engine 如何接管训练循环，区分 ZeRO-1、ZeRO-2 和 ZeRO-3 的分片对象，并根据显存和通信瓶颈选择 CPU/NVMe 卸载或 ZeRO++。
## 1. DeepSpeed 框架与 Engine

DeepSpeed 是一个面向分布式训练的工程框架。ZeRO 是其中用于分摊训练状态的优化方法；`stage=2` 表示分片优化器状态和梯度。DeepSpeed 用配置字典或 JSON 统一描述优化器、精度、数据并行批量和 ZeRO 阶段，并通过 DeepSpeed Engine 接管反向传播与参数更新。`deepspeed.initialize()` 返回模型引擎和由配置创建的优化器。

下面的脚本使用 `torch.cuda` 和 NCCL，运行前需要准备与 CUDA 版本匹配的 PyTorch、DeepSpeed 和 NCCL 环境。可先安装 DeepSpeed：

```bash
pip install deepspeed
```

完整脚本见 [deepspeed-zero-minimal.py](./deepspeed-zero-minimal.py)，从 `related-topics` 目录启动：

```bash
deepspeed --num_gpus=2 deepspeed-zero-minimal.py --zero_stage 2
```

下面展示核心调用。

```python
import deepspeed
import torch

ds_config = {
    "train_micro_batch_size_per_gpu": 8,
    "gradient_accumulation_steps": 1,
    "optimizer": {"type": "AdamW", "params": {"lr": 1e-4}},
    "fp16": {"enabled": True},
    "zero_optimization": {"stage": 2},
}

model_engine, optimizer, _, _ = deepspeed.initialize(
    model=model,
    model_parameters=model.parameters(),
    config=ds_config,
)

for step in range(10):
    inputs = torch.randn(8, 1024, device=model_engine.device)
    targets = torch.randn(8, device=model_engine.device)
    loss = model_engine(inputs, targets)
    model_engine.backward(loss)
    model_engine.step()
```

配置中声明 `optimizer` 后，DeepSpeed 会按配置创建优化器；应用代码不应再创建独立的 `torch.optim.Adam` 并期望它参与更新。`train_micro_batch_size_per_gpu` 表示每个 rank 每次前向处理的样本数，`gradient_accumulation_steps` 表示累积多少次再更新；全局批量还要结合数据并行度计算。启动器提供本机进程编号，脚本调用 `deepspeed.init_distributed()` 建立 NCCL 进程组。

## 2. 为什么需要 ZeRO

数据并行让多张 GPU 处理不同样本，但 DDP 默认在每张 GPU 上复制完整模型状态。训练通常要保存参数、梯度和优化器状态。

以 7B 参数模型为例，FP16 参数和梯度约占 14 GB，Adam 的两个 FP32 moment 约占 56 GB，因此仅这三类状态就约为 84 GB；如果训练还保留 FP32 master weights，再增加约 28 GB。这个估算不包含激活、临时张量和通信缓冲，只用于说明为什么需要把重复的训练状态分片。ZeRO 仍然使用数据并行的计算方式，每个 rank 处理自己的样本；区别在于各 rank 保存的状态范围不同。

## 3. ZeRO 的三个阶段

![DDP 与 ZeRO-1、ZeRO-2、ZeRO-3 对参数、梯度和优化器状态的分片范围](./images/deepspeed-zero-stages.png)

图中每行是一张 GPU，蓝色表示参数，红色表示梯度，绿色表示优化器状态。DDP 在每张 GPU 上复制三类状态；ZeRO 逐阶段缩小这些副本。

| 方法 | 分片对象 | 前向时的参数 | 反向后的梯度 | 优化器更新使用的状态 |
| --- | --- | --- | --- | --- |
| DDP | 无 | 每张 GPU 都有完整参数 | 每张 GPU 都有完整梯度 | 每张 GPU 都有完整状态 |
| ZeRO-1 | 优化器状态 | 每张 GPU 都有完整参数 | 每张 GPU 都有完整梯度 | 每张 GPU 只保存自己的状态分片 |
| ZeRO-2 | 优化器状态、梯度 | 每张 GPU 都有完整参数 | 每张 GPU 只保留自己的梯度分片 | 每张 GPU 只保存自己的状态分片 |
| ZeRO-3 | 参数、梯度、优化器状态 | 计算前临时 AllGather 当前模块参数 | 每张 GPU 只保留自己的梯度分片 | 每张 GPU 只保存自己的状态分片 |

分片阶段越高，常驻显存越低，通信模式、桶大小和重叠策略也会变化。ZeRO-3 主要新增参数的按需 AllGather；实际通信量和等待时间要结合模型、数据并行度和后端配置测量。

### 3.1 ZeRO-1：分片优化器状态

Adam 的两个 FP32 moment 和混合精度训练可能保留的 FP32 master weights 都属于 optimizer states。ZeRO-1 只分片这些状态，参数和梯度仍在每张 GPU 上保留完整副本。

在 DeepSpeed 配置中将 `stage` 设为 `1`。基础配置中的优化器、精度和 batch 设置沿用上一节，下面只列出阶段相关的变化：

```python
ds_config["zero_optimization"] = {"stage": 1}
```

训练循环仍然通过 `model_engine.backward(loss)` 和 `model_engine.step()` 执行。DeepSpeed 在梯度同步后只让每个 rank 使用自己负责的 optimizer states 更新对应参数，因此迁移成本最低。

一次训练的过程仍然是：

1. 每个 rank 用自己的样本执行前向和反向。
2. 各 rank 同步完整梯度。
3. 每个 rank 只读取自己负责参数对应的 optimizer states。
4. 各 rank 更新自己的参数分片，并把更新后的参数提供给后续需要完整参数副本的计算。

ZeRO-1 适合参数和梯度能放入单卡、但优化器状态使峰值显存超出的模型。它对计算路径的改变最少，通信代价也通常低于更高阶段。

### 3.2 ZeRO-2：同时分片梯度

ZeRO-2 在 ZeRO-1 的基础上不再长期保存完整梯度。反向传播过程中，梯度按桶归约；配置采用分片归约路径时，每个 rank 只保留自己负责参数对应的平均梯度，参数仍然保留完整副本。

除了把 `stage` 改为 `2`，还可以设置梯度桶大小。下面只列出需要替换的 `zero_optimization`：

```python
ds_config["zero_optimization"] = {
    "stage": 2,
    "reduce_scatter": True,
    "allgather_bucket_size": 500_000_000,
    "reduce_bucket_size": 500_000_000,
}
```

`reduce_bucket_size` 控制一次归约处理的梯度元素数量；桶较大时通信调用较少，但临时显存需求更高。`allgather_bucket_size` 控制参数收集的批量大小，参数副本仍然完整保留在每张 GPU 上。

以两个 rank 为例，rank 0 和 rank 1 都为同一组参数计算了梯度。完整 AllReduce 会让两个 rank 都得到整组平均梯度；ZeRO-2 的 ReduceScatter 只把前半段交给 rank 0、后半段交给 rank 1。每个 rank 随后使用自己的 optimizer states 更新对应参数分片。

梯度桶决定通信和显存的平衡：

- 桶较大：一次通信处理更多梯度，启动开销较低，但需要更多临时显存，首个桶也可能较晚就绪。
- 桶较小：梯度更早开始通信，但通信调用更多，调度开销可能增加。

ZeRO-2 适合参数副本能放入单卡、但梯度和 optimizer states 共同造成显存压力的模型。

### 3.3 ZeRO-3：参数、梯度和优化器状态全部分片

ZeRO-3 把参数也纳入分片范围。以一个 Transformer block 为例：

1. 每个 rank 平时只保存该 block 的参数分片。
2. 前向计算该 block 前，各 rank 通过 AllGather 临时重建完整参数。
3. block 计算完成后，释放不再需要的完整参数，恢复分片状态。
4. 反向计算需要该 block 时，再次收集参数。
5. 梯度按配置的分片归约路径处理，每个 rank 只保留自己负责的梯度分片。
6. 本地 optimizer states 更新对应参数分片。

配置中把 `stage` 改为 `3`，并可打开通信与计算重叠。下面只列出需要替换的 `zero_optimization`：

```python
ds_config["zero_optimization"] = {
    "stage": 3,
    "overlap_comm": True,
    "contiguous_gradients": True,
    "stage3_prefetch_bucket_size": 500_000_000,
}
```

`overlap_comm` 尝试让参数收集或梯度归约与计算并行进行；`stage3_prefetch_bucket_size` 控制提前收集下一批参数的规模；`contiguous_gradients` 将梯度整理到连续缓冲区，减少碎片。它们改变的是通信调度，不改变 ZeRO-3 的分片对象。

ZeRO-3 适合参数副本无法长期放入单卡、但单个计算模块在收集完整参数后仍能放入单卡的模型。如果单层本身就无法容纳完整参数，必须进一步使用张量并行等计算分片方法。

ZeRO-3 的代价是更频繁的参数通信：每个模块通常需要一次前向参数 AllGather、一次反向参数 AllGather，以及一次梯度 ReduceScatter。DeepSpeed 可以预取下一模块参数并让通信与当前计算重叠，但实际收益取决于模块计算量、通信带宽、桶大小和进程拓扑。

### 3.4 用同一个脚本切换三个阶段

配套脚本把阶段写入 `zero_optimization.stage`，训练循环本身不变，只通过 `--zero_stage` 选择分片范围：

在两张 GPU 上分别运行：

```bash
deepspeed --num_gpus=2 deepspeed-zero-minimal.py --zero_stage 1
deepspeed --num_gpus=2 deepspeed-zero-minimal.py --zero_stage 2
deepspeed --num_gpus=2 deepspeed-zero-minimal.py --zero_stage 3
```

三条命令使用同一个模型和训练循环，变化只有 ZeRO 阶段。这样可以在相同 workload 下比较峰值显存、训练步耗时和通信开销。
## 4. CPU 和 NVMe 卸载

### 4.1 ZeRO-Offload

ZeRO-Offload 将优化器状态移到 CPU 内存，前向和反向仍在 GPU 上运行。梯度产生后传到 CPU，由 CPU 执行优化器更新，再把更新所需的数据传回 GPU。

```python
"zero_optimization": {
    "stage": 2,
    "offload_optimizer": {
        "device": "cpu",
        "pin_memory": True,
    },
}
```

配套脚本也支持 CPU 优化器卸载：

```bash
deepspeed --num_gpus=1 deepspeed-zero-minimal.py \\
    --zero_stage 2 --offload_device cpu
```

`pin_memory=True` 使用页锁定的 CPU 内存，便于 CPU 与 GPU 之间的异步拷贝；是否重叠还取决于具体实现和数据拷贝方式。CPU 内存容量通常大于 GPU 显存，但 PCIe 带宽远低于 GPU HBM，因此 Offload 主要用于让模型能够运行，吞吐量可能下降。

### 4.2 ZeRO-Infinity

CPU 内存仍然不足时，可以把冷参数和缓冲区放到 NVMe：

![ZeRO-Infinity 的 GPU HBM、CPU RAM 和 NVMe SSD 内存层级示意](./images/deepspeed-zero-infinity.svg)

```text
GPU HBM  ← 活跃参数、激活
CPU RAM  ← 优化器状态、参数缓冲区
NVMe SSD ← 冷参数和卸载缓冲区
```

启用参数 NVMe 卸载时，参数可以在计算前沿 NVMe → CPU → GPU 方向预取，传输可以和计算重叠。NVMe 路径必须是已挂载文件系统中的目录，不能填写 `/dev/nvme...` 原始设备路径；异步 I/O 需要系统提供 `libaio`。checkpoint 目录是训练 I/O 路径，不会自动成为 ZeRO-Infinity 的内存层。

参数卸载至少需要指定存储设备和路径；异步 I/O 还可以通过块大小、队列深度和线程数调节：

```python
ds_config = {
    "zero_optimization": {
        "stage": 3,
        "offload_optimizer": {"device": "cpu", "pin_memory": True},
        "offload_param": {
            "device": "nvme",
            "nvme_path": "/local_nvme",
            "buffer_count": 5,
            "buffer_size": 100_000_000,
        },
    },
    "aio": {"block_size": 1048576, "queue_depth": 16, "thread_count": 2},
}
```

使用同一个脚本启用 NVMe 参数卸载时，`--nvme_path` 必须指向已挂载文件系统中的目录：

```bash
ulimit -n 65535
deepspeed --num_gpus=1 deepspeed-zero-minimal.py \\
    --zero_stage 3 --offload_device nvme --nvme_path /local_nvme
```

## 5. ZeRO++：降低通信成本

ZeRO-3 引入参数 AllGather，梯度仍通过 ReduceScatter 归约。ZeRO++ 提供三种优化：

- 量化权重（qwZ）：参数在通信期间使用较低精度表示，接收后再反量化。
- 分层分区（hpZ）：建立 secondary partition group，通过数据重映射和重算减少跨节点的反向参数收集；节点内副本会增加一部分显存。`zero_hpz_partition_size` 是二级组的 rank 数，通常按每个节点参与该组的 GPU 数设置。
- 量化梯度（qgZ）：用量化的 All-to-All 梯度聚合替代原有梯度 collective，常见基线是 ReduceScatter，降低梯度通信量。

![ZeRO-3 与 hpZ 二级分区的跨节点通信示意](./images/deepspeed-hpz.svg)

图中以 2 个节点、每节点 2 张 GPU 为例，只示意参数分片和主要跨节点路径。hpZ 通过额外的二级分区减少反向阶段的跨节点参数收集；前向仍需要按需收集参数。

```python
"zero_optimization": {
    "stage": 3,
    "zero_quantized_weights": True,
    "zero_hpz_partition_size": 2,
    "zero_quantized_gradients": True,
}
```

配套脚本支持分别打开 ZeRO++ 的三个选项。`--enable_hpz` 使用 `--hpz_partition_size` 指定二级分区大小：

```bash
deepspeed --num_gpus=2 deepspeed-zero-minimal.py \\
    --zero_stage 3 --enable_qwz
deepspeed --num_gpus=2 deepspeed-zero-minimal.py \\
    --zero_stage 3 --enable_hpz --hpz_partition_size 2
deepspeed --num_gpus=2 deepspeed-zero-minimal.py \\
    --zero_stage 3 --enable_qgz
```

这里的 `zero_hpz_partition_size=2` 只适用于每个节点有 2 张 GPU 的示例，不是通用常量。量化会改变通信表示，启用前要核对训练精度、硬件和 DeepSpeed 版本的支持范围。

## 6. 如何选择配置

| 现象 | 起点 |
| --- | --- |
| 优化器状态放不下 | ZeRO-1 |
| 梯度也占用过高、参数仍能放下 | ZeRO-2 |
| 参数副本无法长期放入单卡、单层仍能放入 | ZeRO-3 |
| GPU 显存不足、参数可在计算时放入、CPU 内存充足 | ZeRO-Offload |
| CPU 内存也不足、NVMe 可用 | ZeRO-Infinity |
| ZeRO-3 跨节点通信成为瓶颈 | ZeRO++ |

每提高一个阶段，常驻显存通常下降，通信或 I/O 复杂度上升。先用能满足显存的最低阶段建立基线，再测量完整训练步、峰值显存和通信等待时间。

ZeRO 和 FSDP 解决模型状态的存储冗余，不会把单层矩阵乘法自动拆给多张 GPU。单个层也放不进一张卡时，需要张量并行；模型层很多且需要跨设备流水时，需要流水线并行。激活成为峰值瓶颈时，还要单独评估激活检查点。

## 7. 参考资料

- [DeepSpeed ZeRO 官方文档](https://deepspeed.readthedocs.io/en/latest/zero3.html)：ZeRO 阶段、CPU/NVMe 卸载和配置入口。
- [DeepSpeed 配置参考](https://www.deepspeed.ai/docs/config-json/)：`zero_optimization`、参数卸载、优化器卸载和 ZeRO++ 配置项。
- [ZeRO++ 官方说明](https://www.deepspeed.ai/tutorials/zeropp/)：量化权重、分层分区和量化梯度。
