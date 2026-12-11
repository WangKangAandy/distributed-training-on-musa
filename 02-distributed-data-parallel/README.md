# 使用 DDP 实现多 GPU 训练

本章目标：从单卡训练扩展到**单节点多 GPU 数据并行**，讲清三件事——`torchrun` 的进程启动、`DistributedDataParallel` 的梯度同步、`DistributedSampler` 的数据分片。

训练循环本身还是前向、反向、更新；变化是由多个进程一起跑这份代码。单机多卡时，环境与数据都在本机即可；扩展到**多机**时，软件环境通常靠**同一容器镜像**对齐，数据集与检查点则多用共享存储或对象存储（详见 §7）。

```text
├── train_llm.py    # 分布式启动、DDP / ZeRO、DistributedSampler、训练循环
├── data.py         # 加载 / 分词 / 切块（与第 1 章同构）
└── checkpoint.py   # 实验目录、保存与恢复（与第 1 章同构；ZeRO 落盘前由 train_llm consolidate）
```

## 1. 从单卡训练到多 GPU 训练

上一章用一个 Python 进程和一张 GPU 完成训练：读 batch、前向、算梯度、更新参数。

模型变大、或希望缩短训练时间时，可以用多张 GPU 同时算。本章的做法是：由启动器拉起多个训练进程，每个进程绑定一张 GPU，各自持有一份完整模型副本，独立做前向和反向；再用 `DistributedDataParallel`（DDP）在反向时同步梯度，使各副本的参数更新保持一致。进程的启动与绑卡、梯度同步、数据分片，分别由 `torchrun`、DDP、`DistributedSampler` 承担。

以一台 4 卡机器为例：

| | 单卡训练 | 单节点多 GPU |
|---|---|---|
| 进程 | 1 个 | 4 个，每进程绑一张 GPU |
| 数据 | 一个进程看完整数据流 | 各进程看不同样本 |
| 梯度 | 只在本进程里算 | 反向时由 DDP 在进程间同步 |

要让各进程上的模型副本一起有效训练，需要同时满足：

1. 模型和优化器都能放进每张 GPU。
2. 各进程用同样的方式初始化模型。
3. 各进程用同样的优化器设置。
4. 更新前，大家用的是同一份（已同步的）梯度。

训练一步仍然是：

```python
outputs = model(**batch)  # 前向
outputs.loss.backward()   # 反向；DDP 在这里同步梯度
optimizer.step()          # 各进程用同步后的梯度更新本地参数
lr_scheduler.step()
optimizer.zero_grad(set_to_none=True)
```

`backward()` **时，DDP 通过 autograd hook 做梯度归约（先按进程数平均，再求和），并尽量让通信和反向计算重叠**。`optimizer.step()` 只用已经同步好的梯度。依据见 [PyTorch DDP 设计说明](https://docs.pytorch.org/docs/stable/notes/ddp.html)。

![DDP 一步训练](images/ddp-one-step.png)

这张图按逻辑顺序画：各卡本地梯度 → AllReduce 平均 → 各卡用同一份梯度更新。实现里这次归约挂在 `backward()` 的 hook 上，和反向计算重叠，不是整段反向结束后再单独通信一轮。

整条链路可以看成三层分工：

- `torchrun`：启动多个进程，并为每个进程写入环境变量：
  - `RANK`：跨全部节点的全局进程编号（多机时才和本机编号拉开）
  - `LOCAL_RANK`：本机内的进程编号，用来绑定本机 GPU
  - `WORLD_SIZE`：全部节点上的进程总数
- DDP：在反向时同步梯度。
- `DistributedSampler`：让各进程读取不同样本。

## 2. torchrun 是什么

`torchrun` 是 PyTorch 自带的分布式启动器（launcher），等价于：

```bash
python -m torch.distributed.run
```

它按配置拉起多个训练进程，并写入分布式环境变量。它不做前向、反向，也不做梯度同步。

GPU 训练里常见的对应关系是一个进程一张卡：

```text
torchrun
  ├── Worker 0 ── GPU 0
  ├── Worker 1 ── GPU 1
  ├── Worker 2 ── GPU 2
  └── Worker 3 ── GPU 3
```

这些 Worker 跑同一份 `train_llm.py`。进程编号不同，所以绑定的 GPU 不同、读到的数据也不同。

## 3. 使用 torchrun 启动多 GPU 训练

单卡是直接起一个进程：

```bash
python train_llm.py
```

4 张 GPU 时，用 `torchrun` 起 4 个进程：

```bash
torchrun \
    --standalone \
    --nproc-per-node=4 \
    train_llm.py
```

- `torchrun`：启动器。
- `--standalone`：单节点，自动配好本机 rendezvous（进程互相发现的会合点）。多节点的会合方式见[任务启动器](../03-job-launchers/)。
- `--nproc-per-node=4`：每个节点启动的进程数；这里是 4。GPU 训练里通常一卡一进程，因此常等于该节点 GPU 数；写成 `gpu` 则按本机可见 GPU 数量自动取值。
- `train_llm.py`：每个进程执行的脚本。

只换成 `torchrun` 还不够。脚本里仍要初始化进程组、绑定 GPU、用 DDP 包模型，并用 `DistributedSampler` 分数据。

本章实际命令还会带上数据集、日志和调试相关设置：

```bash
cd distributed-training-on-musa/02-distributed-data-parallel
export TORCHELASTIC_ERROR_FILE=../error.json
export OMP_NUM_THREADS=1
torchrun \
    --standalone \
    --nproc-per-node=gpu \
    --redirects 3 \
    --log-dir ../logs \
    train_llm.py \
    -d tatsu-lab/alpaca \
    -m openai-community/gpt2
```

- `--redirects`：重定向开关，把本机 worker 的标准流重定向到 `--log-dir` 下的日志文件。取值是位掩码：`1` 只重定向 stdout，`2` 只重定向 stderr，`3`（即 `1|2`）表示两者都重定向。
- `--log-dir ../logs`：上述重定向日志的目录。
- `TORCHELASTIC_ERROR_FILE`：某个 worker 出错时，把错误写到这个文件。脚本里的 `main` 需要 `@record`（来自 `torch.distributed.elastic.multiprocessing.errors`）才会记下完整堆栈。
- `OMP_NUM_THREADS`：限制每个进程内 OpenMP 可用的线程数（很多 CPU 侧算子、部分库会读这个变量）。不设时，每个进程往往按整机核数去开线程；一卡一进程时就会变成「进程数 × 核数」抢同一台机器的 CPU。**常见写法是设为约** `CPU 核数 / GPU 数`（例如 32 核、8 卡设为 4）。上面示例用 `1`，是先把并行度压到最低，方便排除 CPU 过度订阅。

弹性训练（进程挂了再拉起、节点动态加入）以及 rendezvous 后端的细项，本章不展开。多节点启动见第 3 章，弹性相关见 [elastic-training](../related-topics/elastic-training/README.md)。

## 4. torchrun 启动后发生了什么

执行 `torchrun --standalone --nproc-per-node=4 train_llm.py` 后，会有 4 个进程各自跑一遍脚本，并带上这些环境变量：

| 环境变量 | 含义 | 单节点 4 GPU |
|---|---|---|
| `LOCAL_RANK` | 本节点内的编号，用来选 GPU | 0、1、2、3 |
| `RANK` | 整个任务里的全局编号 | 0、1、2、3 |
| `WORLD_SIZE` | 进程总数 | 4 |

单节点上 `LOCAL_RANK` 和 `RANK` 通常相同。多节点上就不一样了：`LOCAL_RANK` 仍是本机 0 起编，`RANK` 在全局连续编号。两台机器、每台 4 进程时：

```text
Node 0                    Node 1
LOCAL_RANK=0  RANK=0      LOCAL_RANK=0  RANK=4
LOCAL_RANK=1  RANK=1      LOCAL_RANK=1  RANK=5
LOCAL_RANK=2  RANK=2      LOCAL_RANK=2  RANK=6
LOCAL_RANK=3  RANK=3      LOCAL_RANK=3  RANK=7
WORLD_SIZE = 8
```

脚本用 `LOCAL_RANK` 绑定 GPU，不要用 `RANK % 卡数` 去猜（多节点时会绑错）：

```python
import os
import torch

local_rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local_rank)
```

绑好设备之后，再 `init_process_group`，并用 DDP 包装模型。

## 5. 使用 DDP 改造训练代码

下面用 `diff` 对照[第 1 章](../01-single-gpu)的单卡脚本：`-` 是原先写法，`+` 是本章为分布式加上的改动。完整脚本见同目录的 `train_llm.py`。

### 5.1 调用 `dist.init_process_group()` 和 `torch.cuda.set_device()`

调用其他 `dist` API 之前，这两个都必须先调用。

`dist.init_process_group()` 会阻塞，直到 `WORLD_SIZE` 个进程都调用了它。

```diff
+from torch import distributed as dist

 def main():
     parser = _get_parser()
     args = parser.parse_args()

+   rank = int(os.environ["RANK"])
+   local_rank = int(os.environ["LOCAL_RANK"])
+   world_size = int(os.environ["WORLD_SIZE"])

-   device = torch.device(f"cuda") 
+   device = torch.device(f"cuda:{local_rank}")
+   torch.cuda.set_device(device)

+   dist.init_process_group(
+       backend="nccl",
+       rank=rank,
+       world_size=world_size,
+       device_id=device,
+   )
```

- `backend="nccl"`：CUDA GPU 上对应的分布式通信后端。
- `device_id`：告诉进程组当前进程对应哪张 GPU（需与项目使用的 PyTorch 版本一致；较新版本支持该参数）。

如果不调用 `torch.cuda.set_device`，进程可能不会使用正确的 CUDA 设备。

### 5.2 在日志中包含 rank

所有进程可能写到同一个文件；即使只查看一份日志，每条记录带上 rank 也更方便：

```diff
 logging.basicConfig(
-    format=f"[%(asctime)s] %(levelname)s:%(message)s",
+    format=f"[rank={rank}] [%(asctime)s] %(levelname)s:%(message)s",
     level=logging.INFO,
 )
```

### 5.3 使用 DistributedDataParallel

各进程独立读本地 config、在对应 GPU 上建模型，再用 DDP 包装。本章是 `from_config` **从头训练**（随机初始化），不加载预训练权重；SFT / 续训需要另走权重加载路径。

```diff
+from torch.nn.parallel import DistributedDataParallel

 with device:
     config = AutoConfig.from_pretrained(
         args.model_name, local_files_only=True, use_cache=False
     )
     model = AutoModelForCausalLM.from_config(config, dtype=dtype)

+model = DistributedDataParallel(model, device_ids=[local_rank])
```

DDP 是模型包装类，不负责把 batch 分给各个进程。反向时，它在 autograd hook 里对各 rank 的梯度做归约；调用 `optimizer.step()` 时，各进程用的已经是同步后的梯度，这次同步不是由 `step()` 发起的。说明见 https://pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html。

这个类还保证**构造时各进程的模型参数相同**。

它通过一些[特殊的模型钩子](https://github.com/pytorch/pytorch/blob/v2.4.1/torch/nn/parallel/distributed.py#L939)，对所有 rank 的梯度进行归约；下面先除以进程数再求和，得到的是平均梯度：

```python
# 注意：以下为 PyTorch 内部代码，见 https://github.com/pytorch/pytorch/blob/v2.4.1/torch/nn/parallel/distributed.py#L939
gradient = param.grad / self.process_group.size()
gradient = fcol.all_reduce(gradient, "sum", self.process_group)
```

### 5.4 使用 DistributedSampler

每个进程仍持有**完整模型副本**，但不应再各自扫完整数据集。否则等价于把同一批样本算了 `world_size` 遍，全局有效 batch 和优化轨迹都会乱掉。

`DistributedSampler` 并不把数据集物理切成多份文件，而是为每个进程生成**不同的样本索引**。以 1 000 条样本、4 张 GPU 为例（示意，实际还会 shuffle / drop_last）：

```text
原始数据集索引：0 … 999

Rank 0 → 约 0–249
Rank 1 → 约 250–499
Rank 2 → 约 500–749
Rank 3 → 约 750–999
```

让它生效的代码改动非常少。第 1 章里 DataLoader 上的 `shuffle=True`、`drop_last=True` 仍然需要，只是换到 `DistributedSampler` 上（与 `sampler` 并用时不能再写在 DataLoader 上）：

```diff
+from torch.utils.data.distributed import DistributedSampler

 dataloader = DataLoader(
     train_data,
     batch_size=args.batch_size,  # 每进程 batch size
-    shuffle=True,
-    drop_last=True,
     collate_fn=default_data_collator,
+    sampler=DistributedSampler(train_data, shuffle=True, drop_last=True),
 )
```

#### 5.4.1 全局 Batch Size

`--batch-size` / `args.batch_size` 是**每个进程**一次前向看到的样本数。全局 Batch Size（GBS）是一次训练 step 里、全部进程合计处理的样本数：

```text
Global Batch Size = per_device_batch × world_size
```

例如 8 GPU、每卡 batch 4：`GBS = 8 × 4 = 32`。增加 GPU 数而不改每卡 batch 时，GBS 会跟着变大；调学习率或对比实验时要意识到这一点。

#### 5.4.2 `set_epoch`

构造 `DistributedSampler(..., shuffle=True)` 只表示启用打乱；真正生成打乱后的样本索引，发生在每个 epoch **开始遍历** DataLoader、sampler 被迭代的时候。打乱用的随机种子会读入当前的 epoch 编号，因此每个 epoch 开始前要先调用 [set_epoch](https://pytorch.org/docs/stable/data.html#torch.utils.data.distributed.DistributedSampler.set_epoch)：

```diff
 for state["epoch"] in range(state["epoch"], args.num_epochs):
+    dataloader.sampler.set_epoch(state["epoch"])
     for i_step, batch in enumerate(dataloader):
         ...
```

这样每一轮都会得到不同的打乱顺序，同时各 rank 仍然分到互不重叠的子集。单卡时 DataLoader 的 `shuffle=True` 会在每轮重建迭代器时自行换序；分布式下顺序由 sampler 决定，所以要把 epoch 显式传进去。

若使用 `shuffle=False`，索引顺序固定，一般不依赖 `set_epoch` 换序。本章开了 `shuffle=True`，因此每个 epoch 都在内层循环之前调用一次。

### 5.5 只在 rank 0 创建实验目录

实验目录只由 rank 0 创建。`dist.barrier()` 会让进程组里的每个进程在此处等待，直到**全部进程都到达**后再继续。写在 `mkdir` 后面，是为了让其他 rank 等到目录已经就绪，再进入后续训练逻辑。

```diff
+if rank == 0:
     exp_dir.mkdir(parents=True, exist_ok=True)
+dist.barrier()
```

## 6. 优化显存：Zero Redundancy Optimizer

第 1 节的图是普通 DDP：数据分片、梯度 AllReduce 之后，每张卡仍用**完整**优化器状态更新。ZeRO 不改变那条数据与梯度路径，只把 Adam 等状态按参数切到不同进程，避免每张卡各存一份完整优化器。本章用 [ZeRO](https://arxiv.org/abs/1910.02054)：

```diff
+ from torch.distributed.optim import ZeroRedundancyOptimizer

-optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
+optimizer = ZeroRedundancyOptimizer(
+    model.parameters(), optimizer_class=torch.optim.AdamW, lr=args.lr
+)
```

完整断点续训仍要保存这些分片状态。存盘时先由**全体 rank** 调用 `consolidate_state_dict()` 汇总到 rank 0，再只由 rank 0 写入磁盘（避免多进程同时写同一批文件），最后 `dist.barrier()` 等落盘完成（含义见 5.5）。续训时各 rank 读取同一份 `optimizer.pt`，`load_state_dict` 只恢复本进程分片：

```diff
 if state["global_step"] % args.ckpt_freq == 0:
+    optimizer.consolidate_state_dict()
+    if rank == 0:
         save_checkpoint(exp_dir, model, optimizer, lr_scheduler, state)
+    dist.barrier()
```

## 7. 多节点：环境与数据如何对齐

多节点与单节点多 GPU 的训练逻辑相同，只是把进程放到不同机器上。除了 rendezvous（`torchrun` 的 `rdzv`，见[任务启动器](../03-job-launchers/)）和更严格的故障排查外，要先保证各节点上的**软件环境一致**、**数据与检查点路径一致**。

### 7.1 软件环境：同一镜像

各节点（或各 Pod）运行**同一训练镜像**（同一 tag / digest），内含相同的 Python、CUDA/MUSA 栈与依赖，从而保证多机上的软件环境一致。

### 7.2 数据集、权重与检查点

多机训练里，**数据集、模型 config / tokenizer（及权重缓存）、checkpoint** 都要让每个节点上的进程看到同一套内容，路径约定也要一致。训练脚本侧用 `local_files_only=True`，假定这些制品已在挂载路径上就绪。

**Docker（多机）**：各节点先挂同一块共享盘（NFS、并行文件系统等），再启动容器时用**相同的 volume 映射**（主机路径 → 容器内路径一致），例如数据、`$HF_HOME`、输出目录都映到共享盘上的对应目录。

**Kubernetes**：各训练 Pod 挂**同一（组）PVC**，`volumeMounts` 的容器内路径保持一致。多节点并发访问需要支持跨节点的访问模式，数据集常用 `ReadOnlyMany`，检查点目录常用 `ReadWriteMany`（底层多为 NFS / 并行文件系统等 CSI）。实践上也可把只读数据与可写 checkpoint 分成两个 PVC，但都必须是集群内所有相关 Pod 都能挂上的共享存储，而不是某台机器的本地盘——否则 Pod 被调度到别的节点后就读不到进度。

超过一个节点后，错误报告也更重要：网络抖动、镜像或挂载不一致会直接表现为训练失败。

## 8. 本章小结

- 本章定位：单节点多 GPU 数据并行——讲透 `torchrun`、DDP、`DistributedSampler` 三件事。
- `torchrun` 启动进程并提供 `RANK` / `LOCAL_RANK` / `WORLD_SIZE`；DDP 在反向时同步梯度；`DistributedSampler` 按索引分片，每卡仍有完整模型副本。
- `--batch-size` 是每进程 batch；全局 Batch Size = `batch_size × world_size`。
- 原始制品训练前预置，`local_files_only` 禁止启动时下载；tokenization 缓存未命中时仍可能在首次启动执行 `map`。
- ZeRO 存盘前 `consolidate_state_dict()`，再由 rank 0 写出；续训恢复权重、优化器与进度。
- 多机：环境用同一镜像；数据 / 权重缓存 / 检查点用共享盘或 PVC 对齐挂载。启动、会合与容错见后续章节。
