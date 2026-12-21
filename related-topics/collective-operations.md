# 集合通信专题：从原理到分布式训练实践

本文面向已经了解 Python 张量和多进程基本概念的读者。读完后，你应能根据数据的来源、处理方式和结果归属选择集合通信操作，并理解它们在 DDP、FSDP、TP 和 MoE 中承担的作用。

## 1. 集合通信（Collective Communication）基础

### 1.1 什么是集合通信

点对点通信（Point-to-Point）由一对进程发送和接收数据，调用方需要自己安排发送方、接收方和匹配顺序。**集合通信由一组进程共同完成，规定数据如何组合、结果交给谁。** 例如，进程 2 要把配置发给另外三个进程，可以逐个发送，也可以让四个进程共同调用一次广播（Broadcast）。参与进程只需要遵守同一个集合通信接口的约定，具体的传输路径交给通信后端安排。

![左侧由进程 2 分别联系三个接收者，右侧四个进程共同参与一次广播](./images/collective-group.svg)

*图 1　广播只需指定进程组和数据源，传输路径由通信后端选择。*

### 1.2 为什么需要集合通信

四个进程分别处理了 10、20、30、40 个样本。只在一个进程写日志，就把总数 100 归约到该进程；若每个进程都按总数决定是否停止，就把结果交给所有进程。前一种需求选择 Reduce，后一种选择 AllReduce；它们计算的都是同一个总和，区别在于结果的副本数。

进程数变化时，程序仍按需求选择操作，通信库负责安排收发和计算。集合通信把“多个进程如何协作”表达成一个操作，避免应用代码逐个编排发送和接收。

### 1.3 Process Group、Rank、World Size 与 Root

| 术语 | 含义 | 本文取值 |
| --- | --- | --- |
| Process Group（进程组） | 一次集合通信的参与范围 | 包含四个进程的默认组 |
| Rank（进程编号） | 进程在组内的编号，决定数据块的顺序 | 0、1、2、3 |
| World Size（组大小） | 参与该组的进程数 | 4 |
| Root（根进程） | 某次操作指定的源或目标 | rank 2 |

例如，全局 rank 4～7 按顺序组成子组时，组内 rank 0 对应全局 rank 4。PyTorch 中 `src`、`dst` 默认使用全局进程组编号；接口提供 `group_src`、`group_dst` 时，才使用当前子组内编号。

### 1.4 集合通信的基本特点与约束

**组内各进程必须按相同顺序参与通信。** 即使只有 root 读取收集结果，其他进程也要参加收集。若有进程跳到下一次广播，通信可能报错或一直等待。

同一次操作的 root 和归约方式须一致，收发双方的张量类型和数据量须匹配。gather、scatter 等等长接口要求各进程对应的张量大小相同；变长交换要使用支持 split sizes 的接口，并先约定每个来源和目标之间的数据量。

同步集合调用返回时，本地输出满足该操作的语义；异步调用返回不等于通信已经完成，也不等同于屏障。需要等组内所有进程都到达同一处、再开始下一段独立代码时，才使用屏障 `dist.barrier()`。

### 1.5 PyTorch Distributed 与通信后端（NCCL、Gloo、MCCL）

`torch.distributed` 提供通信接口，进程组的后端负责执行。在后端支持的前提下，CUDA 张量常使用 NCCL，CPU 张量可以使用 Gloo，MUSA 环境可以使用 MCCL。后端决定支持的设备、数据类型和具体算法，但不改变集合通信的输入输出语义。

![PyTorch 的同一个 all_reduce 接口可以通过 NCCL、Gloo 或 MCCL 操作对应设备上的张量](./images/collective-backends.svg)

*图 2　示例使用 CPU 和 Gloo。MUSA 可通过 `torch_musa` 注册 MCCL。*

## 2. 基础集合通信操作

Broadcast 和 Scatter 从 root 发出数据，Gather 和 Reduce 把结果交给 root。前两种是一对多：Broadcast 复制同一份数据，Scatter 分发不同数据块；后两种是多对一：Gather 保留每份原值，Reduce 合并对应位置的值。

在仓库根目录运行[配套脚本](./collective-operations.py)。`--standalone` 启用单机会合服务，`--nproc-per-node` 指定本机进程数：

```bash
torchrun --standalone --nproc-per-node=4 related-topics/collective-operations.py
```

四个进程运行同一份代码。`dist` 代表 `torch.distributed`，`rank` 是当前进程编号，`size = 4`，`root = 2`。

### 2.1 Broadcast（广播）

**Broadcast 把源进程的数据完整复制给组内所有进程**，例如分发统一配置。

![rank 2 提供一份输入，四个 rank 各获得一份完整副本](./images/collective-broadcast.png)

图中每列代表一个 rank。左侧由 rank 2 提供输入，右侧四个进程都得到 `[10, 20, 30, 40]`。

```python
if rank == root:
    data = torch.tensor([10, 20, 30, 40])
else:
    data = torch.empty(4, dtype=torch.int64)  # 预留四个位置
dist.broadcast(data, src=root)  # 指定数据从哪里来
```

源进程用 `data` 提供内容，其他进程用相同大小和类型的 `data` 接收。Broadcast 的输出大小与输入相同；从 root 的角度看，root 只提供一份数据，接收方数量增加不会改变这份输入的大小。它适合分发模型初始化状态、共享超参数、随机种子和控制标志。通信总量仍会随接收方增加而增加，后端通常通过树或分层算法让多个接收方同时获取数据。输入为 `N` 个元素时，每个 rank 最终都有 `N` 个元素。

### 2.2 Scatter（分发）

**Scatter 按目标 rank 分发不同的数据块**，例如给各进程分配任务。

![rank 2 的四块数据按顺序分发，rank 0 到 3 各得一块](./images/collective-scatter.png)

rank 2 将 `[10, 20, 30, 40]` 等分。rank 0～3 依次得到 `[10]`、`[20]`、`[30]`、`[40]`，root 自己也按编号取块。

```python
blocks = list(data.chunk(size)) if rank == root else None
piece = torch.empty(1, dtype=data.dtype)  # 每个进程接收一个元素
dist.scatter(piece, scatter_list=blocks, src=root)
```

`chunk` 在 root 本地切块，`scatter` 负责分发。若已有分块列表，可以直接分发。Broadcast 发给所有进程相同的数据，Scatter 发给各进程不同的数据；如果每个进程能够独立读取自己的数据，通常直接使用数据采样器比先集中到 root 再 Scatter 更省一次集中式 I/O。Scatter 适合数据已经集中在 root 的场景；数据本来分散在各进程时，先收集再分发会增加额外开销。root 准备的输入总量为 `world_size × N` 时，每个 rank 接收 `N` 个元素。

### 2.3 Gather（收集）

**Gather 把各进程的原始数据按 rank 顺序收集到目标进程。**

![四个进程各提供一块，只有 rank 2 得到按来源顺序排列的四块](./images/collective-gather.png)

沿用上例的 `piece`，蓝、红、绿、黄分别来自 rank 0～3。接收方 rank 2 自己的 `[30]` 排在第三位。

```python
gathered = [torch.empty_like(piece) for _ in range(size)] if rank == root else None
dist.gather(piece, gather_list=gathered, dst=root)  # 指定数据到哪里去
```

只有 rank 2 分配接收列表。`torch.cat(gathered)` 将四个张量拼成 `[10, 20, 30, 40]`。Gather 是 Scatter 的反向数据流：Scatter 从一个 root 发出不同块，Gather 将各 rank 的块收回一个 root。收集预测结果时，可一并收集样本 ID 来恢复样本顺序。各 rank 的记录数量不同时，先交换数量并补齐张量，或使用支持对象收集的接口。每个 rank 提供 `N` 个元素时，root 需要接收并保存 `world_size × N` 个元素，root 可能成为集中处理瓶颈。

### 2.4 Reduce（归约）

**Reduce 将各进程输入中相同位置的元素合并，只把结果交给目标进程。**

![四份输入逐元素相加，目标 rank 2 得到与一份输入等长的和](./images/collective-reduce.png)

```python
total = piece.clone()  # 保留 piece 供下一例使用
dist.reduce(total, dst=root, op=dist.ReduceOp.SUM)
```

`SUM` 逐元素求和，rank 2 得到 `[100]`。只有目标进程的缓冲区保证包含最终结果；其他 rank 不保证得到归约结果，其缓冲区状态不应作为后续逻辑依据。`MAX` 和 `MIN` 分别求最大值和最小值。Reduce 适合集中记录 loss、样本数、正确数、梯度范数和耗时等统计量。每个 rank 输入 `N` 个元素时，root 最终只保存 `N` 个归约结果。

四个进程各提交 `N` 个元素时，Gather 在目标进程保留 `4N` 个原值，Reduce 得到 `N` 个归约结果。只有一个进程需要结果时，Reduce 通常不需要把结果复制给其他 rank；实际耗时由后端算法决定。Gather 的接收缓冲区集中在 root，rank 数增加时 root 需要处理的输出也按 `world_size × N` 增长。

## 3. 进阶集合通信操作

以下四种操作中，每个进程都提供输入，也都得到结果，无须指定 root。AllGather 保留所有输入，AllReduce 合并所有输入，ReduceScatter 合并后只保留分片，AllToAll 则为不同目标保留不同的数据块。

### 3.1 AllGather（全收集）

**AllGather 让每个进程都收集到全组的原始数据。**

![四个 rank 的数据块按编号排列，每个 rank 都获得全部四块](./images/collective-allgather.png)

图中每个进程贡献一种颜色的 `N` 个元素，收集后都持有四种颜色共 `4N` 个元素。

```python
parts = [torch.empty_like(piece) for _ in range(size)]
dist.all_gather(parts, piece)
```

每个 rank 都要分配接收列表，执行 `torch.cat(parts)` 后都得到 `[10, 20, 30, 40]`。如果每个 rank 提供 `N` 个元素，每个 rank 的完整输出就是 `world_size × N` 个元素，其中本地已有 `N` 个，其余来自其他 rank。AllGather 适合收集特征、预测结果、嵌入和分片参数，但完整副本会让每个 rank 都承担输出显存。数据规模和 rank 数同时增大时，AllGather 的输出和传输压力会快速增加，因此 FSDP 等分片策略只在当前计算单元需要时收集参数。

### 3.2 AllReduce（全归约）

**AllReduce 逐元素归约，各进程都得到完整结果。** 例如，多个进程可以用它汇总同一组参数的梯度。

![四个进程的同位置元素求和，四个输出完全相同](./images/collective-allreduce.png)

接下来三个例子共用一组输入。图中每个 rank 占一列，表中改为一行。A、B、C、D 对应张量的四个位置。

| 输入 | A | B | C | D |
| --- | ---: | ---: | ---: | ---: |
| rank 0 | 1 | 2 | 3 | 4 |
| rank 1 | 5 | 6 | 7 | 8 |
| rank 2 | 9 | 10 | 11 | 12 |
| rank 3 | 13 | 14 | 15 | 16 |
| **逐列求和** | **28** | **32** | **36** | **40** |

```python
x = torch.arange(1, 5) + 4 * rank
full = x.clone()  # 原地归约副本
dist.all_reduce(full, op=dist.ReduceOp.SUM)
```

A 列的和为 `1 + 5 + 9 + 13 = 28`。各进程的 `full` 都是 `[28, 32, 36, 40]`，除以进程数即可得到等权平均值。DDP 通常使用 AllReduce 同步梯度，平均梯度后各副本可以继续锁步更新。AllReduce 会把每个位置的贡献合并，并在每个 rank 保留完整结果；当参数很多、梯度桶很大时，通信可能成为训练瓶颈。它的输出大小仍是每个 rank 的输入大小，但每个 rank 都要参与归约并获得结果，实际传输量取决于 rank 数、消息大小和后端算法。

### 3.3 ReduceScatter（归约分发）

**ReduceScatter 逐元素归约，每个进程只得到自己负责的一段结果。**

![四个输入各分成四段，对应段归约后按段号交给各 rank](./images/collective-reduce-scatter.png)

横看图中第三段，对应表格的 C 列。rank 2 负责这一段，得到 `3 + 7 + 11 + 15 = 36`。

```python
shard = torch.empty(1, dtype=x.dtype)
dist.reduce_scatter_tensor(shard, x, op=dist.ReduceOp.SUM)
```

四个进程分别得到 `[28]`、`[32]`、`[36]`、`[40]`。每个进程输入 `4N` 个元素时，输出为 `N` 个元素。与 AllReduce 相比，ReduceScatter 不复制完整归约结果，因此适合每个 rank 只负责一段梯度或激活的情况。FSDP 在反向阶段就利用这种“归约后只保留分片”的语义。

### 3.4 AllToAll（全互换）

**AllToAll 让每个进程向每个目标发送一块数据，同时从每个来源接收一块。**

![每个进程把不同颜色的块发往不同目标，各目标按来源顺序收齐同色的块](./images/collective-alltoall.png)

图中颜色表示目的地，深浅区分来源。四个绿色块都发往 rank 2，它保留四个原值 `[3, 7, 11, 15]`。

```python
received = torch.empty_like(x)
dist.all_to_all_single(received, x)
```

这里沿第 0 维等分输入。发送时按目标排列，接收时按来源排列。比如 rank 1 的第 3 个元素 7 发往 rank 2，排在第 2 位。AllToAll 保留每个来源的块，不进行逐元素求和，因此它适合 token 路由、序列重排和需要按目标重新分布激活的张量并行。每个 rank 都向多个目标发送数据，也从多个来源接收数据；在相同的每 rank 数据规模和典型实现下，rank 数增加通常会带来比单 root 收发更高的通信压力。若每个 rank 向每个目标发送 N 个元素，每个 rank 最终仍接收 world_size × N 个元素，但这些元素按来源重新排列。

| 接收方 | 收到的内容（按来源 rank 0～3 排列） |
| --- | --- |
| rank 0 | `[1, 5, 9, 13]` |
| rank 1 | `[2, 6, 10, 14]` |
| rank 2 | `[3, 7, 11, 15]` |
| rank 3 | `[4, 8, 12, 16]` |

看第 3.2 节的表格：AllToAll 分发**各列原值**，ReduceScatter 分发**各列的和**，AllReduce 让每个进程都得到**全部列的和**。这三个操作的输入形状可以相同，但“是否归约”和“结果复制给谁”完全不同。

## 4. 集合通信操作之间的关系

在进程组、块顺序和归约运算相同时，以下组合在数学上等价。浮点求和顺序不同，结果可能有舍入差异。

![用基础操作分别组合出 AllReduce、AllGather、ReduceScatter 和 AllToAll](./images/collective-relations.svg)

*图 3　用基础操作组合出进阶操作。左侧组合描述逻辑结果，右侧接口直接完成相同的结果；实际后端可以使用更高效的专用算法。*

Reduce 先把各 rank 的对应位置合并到一个进程，再由 Broadcast 把完整结果复制给所有进程，逻辑上得到 AllReduce。Gather 与 Broadcast 组合后得到 AllGather：先保留各 rank 的原值，再把完整拼接结果复制给所有进程。

Reduce 与 Scatter 组合后得到 ReduceScatter：先形成完整的归约结果，再按 rank 分发各段。ReduceScatter 的语义只要求每个 rank 得到自己的归约分片，因此实际后端不必真的先在 root 上生成完整结果。

ReduceScatter 后接 AllGather 可以恢复 AllReduce 的完整结果。前者让每个 rank 先拿到一段已经归约的结果，后者再把这些分片收集到每个 rank。只需要本地分片时，停在 ReduceScatter 就能省去后续收集。

AllToAll 可以看作每个 rank 轮流作为 Scatter 的源：每个源都把自己的不同数据块发往所有目标，目标进程再按来源顺序收集这些块。它保留数据来源，不执行 Reduce 的逐元素合并。



## 5. 集合通信的实现原理

### 5.1 集合通信的语义与底层实现

第 3.3 节中，rank 2 只输出 `[36]`。本示例所用版本的 Gloo 实现观察到先在输入副本上执行 AllReduce，再从 `[28, 32, 36, 40]` 中取出 36；这属于具体后端实现，不是 ReduceScatter 的通用算法。第 5.4 节的环形算法则让四个进程各自完成一块的归约。

**接口规定每个进程得到什么，算法决定数据走哪条路径、在哪里合并。**

### 5.2 通信延迟、带宽与数据量

```text
单次传输耗时 ≈ 启动延迟 + 数据量 / 有效带宽
```

假设启动延迟为 5 微秒，有效带宽为 20 GB/s。按十进制单位，传 20 KB 只需搬运 1 微秒，合计约 6 微秒；传 20 MB 需搬运 1 毫秒，启动开销占比就很小了。

多条链路能并行传输，估算耗时要看串行依赖的轮数和每轮的数据量。

### 5.3 Ring Algorithm（环形算法）

四个进程按 `0 → 1 → 2 → 3 → 0` 连成逻辑环。每轮 rank 0 向 rank 1 发送，同时从 rank 3 接收。

![四个 rank 形成有向环，每轮同时向下游发送、从上游接收](./images/collective-ring.svg)

*图 4　环上的顺序可按设备互连拓扑选择。*

将张量切成四块，四条边就能同时传送不同的块。

### 5.4 Ring AllReduce 的执行过程

把第 3.2 节的 A、B、C、D 四列分别交给 rank 0～3 完成归约。本例每块只有一个数。

**第 1～3 轮：ReduceScatter。** 第一轮，rank 0 发 D，rank 1 发 A，rank 2 发 B，rank 3 发 C。每个接收方把收到的数与本地同一块相加，下一轮转发刚算出的部分和。

![环形归约的前三轮，每一列是一条有向边，色块为发出的部分和，下方是接收端的加法](./images/collective-ring-rs.svg)

*图 5　横向读一轮的四次并发传输，沿同一颜色追踪一个块。每格上方是发送值，下方是接收方的计算。*

跟着蓝色的 A 块走：

1. **rank 1 → 2**：发出 5。rank 2 加上本地的 9，得到 14。
2. **rank 2 → 3**：发出 14。rank 3 加上 13，得到 27。
3. **rank 3 → 0**：发出 27。rank 0 加上 1，得到 28。

第三轮结束时，rank 0～3 分别持有 `A=28`、`B=32`、`C=36`、`D=40`。

**第 4～6 轮：AllGather。** 各进程先发出自己完成的块，再转发上一轮收到的块，按块号保存结果。

![环形收集的后三轮，四个已完成的块各转发三次，所有 rank 都获得全部块](./images/collective-ring-ag.svg)

*图 6　A 从 rank 0 依次传给 1、2、3，其余三块同时沿环前进。*

rank 0 依次收到 D、C、B，加上已有的 A，按块号排成 `[28, 32, 36, 40]`。

设有 `P` 个进程，每个进程的归约输入为 `S` 字节，等分成 `P` 块。下面只计每个进程发送的有效载荷，接收量与之相同。

| 阶段 | 轮数 | 每个进程的发送量 | 4 个进程、每份输入 64 MiB |
| --- | ---: | --- | ---: |
| ReduceScatter | `P - 1` | `(P - 1) × S / P` | 48 MiB |
| AllGather | `P - 1` | `(P - 1) × S / P` | 48 MiB |
| 合计 | `2 × (P - 1)` | `2 × (P - 1) × S / P` | 96 MiB |

收集阶段开始时，每个进程已有 16 MiB，再接收 48 MiB 就凑齐了 64 MiB。

### 5.5 Tree Algorithm（树形算法）

树形 AllReduce 让不同分支先独立归约，再将部分和逐层送往树根。树根得到总和后，结果沿树向下传播。下图只跟踪 A 块。

![树形归约中 rank 3 向 1 发送 13，rank 1 向 0 发送 18，rank 2 向 0 发送 9，最后从根向下广播 28](./images/collective-tree.svg)

*图 7　R 表示 rank，左侧节点标注本地输入，边上的数字是发送值。右侧节点标注广播后的结果。*

左侧 R1 将自己的 5 与 R3 的 13 相加，向 R0 发送 18。R2 可以独立发送 9。R0 再加上自己的 1，得到 `1 + 18 + 9 = 28`。图中的树根是算法内部的汇合点，调用 AllReduce 的进程无须指定 root。

### 5.6 Ring 与 Tree 的对比及适用场景

| 关注点 | 上述单环分块算法 | 平衡二叉树上的归约与广播 |
| --- | --- | --- |
| 数据依赖 | 每个阶段沿环传递 `P - 1` 轮 | 每个阶段沿树传递约 `log₂ P` 层 |
| 链路利用 | 各进程同时在相邻链路上传输 | 不同分支可并行，内部节点承担转发 |
| 主要取舍 | 分块流水利于持续传输，进程多时轮数增加 | 路径较短，需考虑内部节点的带宽压力 |

启动延迟占比高时，减少依赖层数更有价值；大块数据持续传输时，链路利用率更重要。后端也可以用双树平衡转发负载。

## 6. 集合通信在分布式训练中的应用

### 6.1 如何选择合适的集合通信操作

| 谁提供输入 | 下一步需要什么 | 谁接收 | 操作 |
| --- | --- | --- | --- |
| 一个进程 | 相同的完整数据 | 每个进程 | Broadcast |
| 一个进程 | 各自负责的数据块 | 每个进程各一块 | Scatter |
| 全部进程 | 保留所有来源的原值 | 一个进程 | Gather |
| 全部进程 | 合并后的值 | 一个进程 | Reduce |
| 全部进程 | 保留所有来源的原值 | 每个进程 | AllGather |
| 全部进程 | 完整的归约结果 | 每个进程 | AllReduce |
| 全部进程 | 归约结果中的一段 | 每个进程各一段 | ReduceScatter |
| 全部进程 | 各来源专门发给自己的块 | 每个进程按来源收集 | AllToAll |

两个进程分别在 2 个样本中答对 1 个、在 20 个样本中答对 16 个。

- **计算全局准确率**：Reduce 汇总答对数和样本数，目标进程得到 `[17, 22]`，再计算 `17 / 22 ≈ 77.27%`。
- **查看错分记录**：两边分别有 1 条、4 条。`dist.gather` 要求张量等大，可先交换条数，补齐到 4 条再收集，最后按原始条数取出 5 条有效记录。

### 6.2 DDP 中的梯度同步

DDP 的各进程持有完整模型，处理不同样本。默认 DDP 在反向传播中通过 AllReduce 同步梯度，让各进程得到相同的平均梯度。

以第 3.2 节的四行为局部梯度，等权平均后得到 `[7, 8, 9, 10]`。

### 6.3 ZeRO-3 / FSDP 中的参数收集与梯度归约

ZeRO-3 和 FSDP 全分片将参数、梯度和优化器状态分散到各进程。以一个前向后释放完整参数的 FSDP 模块为例：

1. **收集参数。** 各进程分别保存权重 10、20、30、40。前向前通过 AllGather 恢复模块权重，算完释放临时副本，反向需要时再次收集。
2. **归约梯度。** 沿用第 3.2 节的输入，在四个 rank 等权且本地样本量相同的前提下，rank 2 通过 ReduceScatter 得到 `3 + 7 + 11 + 15 = 36`，用平均梯度 `36 / 4 = 9` 更新权重 30。

### 6.4 TP / SP 中的激活通信

在张量并行（TP）的行并行线性层中，同一份输入的特征和权重按对应维度切分。忽略偏置，两张卡分别算出 `X₀W₀`、`X₁W₁`。两者贡献给相同的输出位置，完整输出是它们的和。

- 下一层在两张卡上都需要全部输出，使用 **AllReduce**。
- 下一层按序列分段执行，例如序列并行（SP）中的归一化操作，使用 **ReduceScatter** 直接把求和结果按序列分给各卡。后续投影需要完整序列时，再用 **AllGather** 收集各段。

### 6.5 MoE 专家并行中的 AllToAll

混合专家模型（MoE）的路由器为 token 选择专家。假设每个 rank 放一个专家，每个 token 只选一个专家。沿用第 3.4 节的输入，把 1～16 看作 token 编号，并假设各行已按目标专家排好。

第一次 AllToAll 后，rank 2 的专家收到编号 3、7、11、15 对应的激活。计算结束后，再按来源把结果发回，原进程恢复 token 的本地顺序。例如 7 的结果回到 rank 1，而 11 的结果留在 rank 2。

各专家收到的 token 数可能不同。每行激活对应一个 token 时，可先用 AllToAll 交换计数，再用 `all_to_all_single` 传输激活：

- `input_split_sizes` 按**目标**排列，表示要给各进程发送多少行。
- `output_split_sizes` 按**来源**排列，表示将从各进程接收多少行。

### 6.6 大模型训练中的通信性能瓶颈

在多个 rank 的时间线上，先找出下一项计算在等什么。

| 观察到的现象 | 优先核对 |
| --- | --- |
| 许多短小的归约分散在反向过程中 | 每次消息大小、调用次数，以及是否能合并小消息 |
| 大块参数收集结束后，下一层才开始计算 | 分片组大小、实际带宽、通信是否跨节点 |
| 一个专家处理的 token 显著更多，其他进程先进入下一次交换 | 每个专家的 token 数和各 rank 到达通信点的时间差 |

### 6.7 计算与通信重叠（Communication-Compute Overlap）

DDP 把梯度分桶，按桶归约。桶 A 就绪时，如果桶 B 的计算不依赖 A 的归约结果，两者就有机会同时进行。

![串行时先计算两个桶再归约；重叠时计算 B 期间完成归约 A，只剩归约 B 需要等待](./images/collective-overlap.svg)

*图 8　上方是串行对照，下方是可重叠的理想时序，横轴为时间。A、B 表示两个梯度桶，色块长度仅为示意。实际 DDP 由反向传播钩子标记梯度就绪，并按一致的桶顺序发起归约。*

归约 A 被计算 B 覆盖，通信量相同，等待时间却缩短了。桶太大会推迟首次归约，太小则增加启动开销。调节桶大小时，比较反向计算结束后的等待时间和完整训练步耗时。

## 7. 参考资料

- [PyTorch 2.10 分布式通信接口](https://docs.pytorch.org/docs/2.10/distributed.html) · [torch_musa 的 MCCL 后端说明](https://github.com/MooreThreads/torch_musa/blob/main/README.md)：组、接口参数与后端。
- [NCCL 集合通信操作](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html) · [环形通信](https://developer.nvidia.com/blog/fast-multi-gpu-collectives-nccl/) · [双二叉树](https://developer.nvidia.com/blog/massively-scale-deep-learning-training-nccl-2-4/)：通信语义和算法。
- [DDP 设计说明](https://docs.pytorch.org/docs/2.10/notes/ddp.html) · [FSDP2](https://docs.pytorch.org/docs/2.10/distributed.fsdp.fully_shard.html) · [DeepSpeed ZeRO](https://deepspeed.readthedocs.io/en/latest/zero3.html)：梯度同步、分片和通信重叠。
- [PyTorch 张量与序列并行教程](https://docs.pytorch.org/tutorials/intermediate/TP_tutorial.html) · [Megatron Core 专家并行](https://docs.nvidia.com/megatron/moe)：激活重分布与 token 交换。
