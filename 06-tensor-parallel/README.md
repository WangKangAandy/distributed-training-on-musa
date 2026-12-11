# 6. 使用张量并行拆分层内计算

前几章通过 FSDP 分散模型状态的存储，计算时仍需聚合模块所需的完整参数。本章介绍张量并行（TP）：让多张 GPU 直接使用各自的权重分片，共同完成一个算子的计算。

## 6.1 从 FSDP 的参数分片到 TP 的计算分片

FSDP 降低了每张卡长期保存参数、梯度和优化器状态的开销。执行一个模块时，各 rank 先得到该模块的完整参数，再独立处理自己的输入。**如果单个大型矩阵本身及其计算所需的激活超出了单卡容量，就需要进一步拆分这个算子**。

TP 将权重矩阵沿指定维度分片，并让输入、局部矩阵乘法和输出布局配合起来。每张 GPU 计算一个算子的一部分，通过通信把这些部分连接成完整的数学运算。这样可以**降低被分片矩阵的单卡存储和计算负担，使更大的层能够由多卡协作执行**。

| 观察角度 | FSDP | TP |
| --- | --- | --- |
| 同组 rank 的输入 | 各自处理不同 batch | 共同处理同一个逻辑 batch |
| 权重存储 | 按 FSDP 维度保存分片 | 按算子的输入或输出特征维度保存分片 |
| 执行矩阵乘法时 | 先聚合该模块所需的完整参数 | 直接使用局部权重计算部分结果 |
| 主要通信对象 | 参数、梯度 | 激活、激活梯度及布局转换所需的数据 |
| 优化器更新 | 更新本地参数分片 | 更新本地参数分片，复制参数遵循相应梯度归约规则 |

在一个包含 $T$ 张 GPU 的 TP 组内，将权重矩阵均匀分为 $T$ 份，每张 GPU 保存其中一份。因此，每卡保存的元素数等于该矩阵元素总数除以 $T$。这里的 $T$ 是 TP 组内的卡数。Norm 等复制参数、通信缓冲和部分激活仍占空间，因此总显存收益需要按各模块的布局计算。

**TP 需要在层内频繁通信。一个 TP 组通常优先放在高速互连的设备上，常见安排是节点内 TP、节点间 FSDP。两者也可以组合：TP 先拆分矩阵计算，FSDP 再管理不同数据副本之间的状态**，具体接法见[第 7 章](../07-2d-parallel/README.md)。

## 6.2 用一个 Linear 层理解 TP

### 6.2.1 输入、权重和输出的形状

先忽略 bias，使用数学记法：

$$
Y = XW
$$

- 输入：$X$ 的形状是 $[M,H_{in}]$，$M$ 是本次参与计算的 token 位置数；语言模型中可以把 batch 和 sequence 展平，得到 $M=B\times S$。
- 权重：$W$ 的形状是 $[H_{in},H_{out}]$。
- 输出：$Y$ 的形状是 $[M,H_{out}]$。

下面以两张 GPU 为例，所有被切分的维度均能被 2 整除。PyTorch 的 `nn.Linear.weight` 按 $[H_{out},H_{in}]$ 存储，实际计算为 `X @ weight.T`。所以数学图中的“切 W 的列”，对应 PyTorch 存储权重的第 0 维；“切 W 的行”对应存储权重的第 1 维。

### 6.2.2 Colwise：分别计算不同输出特征

将权重沿输出特征维度拆成两块：

$$
W = [W_0\; W_1]
$$

两张 GPU 接收相同输入 $X$，各自只保存一块权重：

$$
Y_0 = XW_0
$$

$$
Y_1 = XW_1
$$

局部输出的形状都是 $[M,H_{out}/2]$。它们分别对应不同输出特征，按特征顺序拼接即可表示完整输出：

$$
Y = [Y_0\; Y_1]
$$

![Colwise 将权重按输出特征切分，各 GPU 用相同输入计算不同输出片段](images/diagram-a.jpeg)

图片来源：[Lightning TP 教程](https://lightning.ai/lightning-ai/studios/tensor-parallelism-supercharging-large-model-training-with-pytorch-lightning#column-wise-parallel)。图右侧拼成完整输出表达的是逻辑结果。`ColwiseParallel()` 默认保留输出分片；只有后续模块要求复制布局时，才需要通过 all-gather 得到完整输出。

这里的 all-gather 收集各 rank 的不同输出片段，按对应位置拼起来。它不把片段的数值相加。保留分片则可以让后续计算直接消费局部特征。

### 6.2.3 Rowwise：分别计算同一输出的部分贡献

把输入沿特征维度切开，同时将权重沿输入特征维度切开：

$$
X = [X_0\; X_1]
$$

$$
W = \begin{bmatrix}W_0\\W_1\end{bmatrix}
$$

每张 GPU 计算一个局部乘积：

$$
Z_0 = X_0W_0
$$

$$
Z_1 = X_1W_1
$$

两个局部结果的形状都是 $[M,H_{out}]$。它们对应相同输出位置的不同累加项，完整输出需要逐元素求和：

$$
Y = Z_0 + Z_1
$$

`RowwiseParallel()` 的默认输出是复制布局，因此对局部结果执行 all-reduce 求和，让每个 rank 都得到完整输出。如果输出指定为沿序列分片，归约与分发可以通过 reduce-scatter 完成，后文的 Sequence Parallel 就使用这条路径。

### 6.2.4 把 Colwise 和 Rowwise 接起来

前一层 Colwise 产生的输出特征分片，可以直接作为后一层 Rowwise 的输入分片。中间的逐元素激活函数也能在局部执行，直到 Rowwise 末尾再归约结果。

![两层线性计算中，Colwise 输出分片直接进入 Rowwise，末尾求和得到结果](images/diagram-b.jpeg)

图片来源：[Lightning TP 教程](https://lightning.ai/lightning-ai/studios/tensor-parallelism-supercharging-large-model-training-with-pytorch-lightning#combined-parallel-layers)。图按逻辑计算顺序展示两层的配对。采用复制输出时，末尾加号在实现中对应 all-reduce；采用序列分片输出时，对应 reduce-scatter。

反向同样需要遵循这些布局。以复制输入的 Colwise 层为例，各 GPU 对输入梯度只算出一部分贡献，需要归约才能传给上游；各自的权重梯度则对应自己保存的权重分片。PyTorch 的 DTensor 和自动求导会依据布局组织这些通信。因而分析 TP 成本时，需要同时考虑前向与反向。

## 6.3 一个 TP 组如何与数据并行配合

### 6.3.1 同一个 TP 组协作处理一份 batch

两张卡分别计算 $XW_0$ 和 $XW_1$ 时，它们必须针对同一份逻辑输入 $X$，这样结果才能拼成同一次运算。对于模型入口，本章让同一 TP 组读到相同的 token batch；进入模型内部后，激活可以在特征分片、序列分片和复制布局之间转换。

这里的 DP 指数据并行维度，可以由 DDP 或 FSDP 实现。它决定有多少份模型计算分别处理不同的数据；参数如何保存，则取决于具体实现。纯 DDP 中每卡保存完整模型参数，纯 FSDP 中每卡保存参数分片、计算前按需聚合，但两者都让每个 rank 完成自己那份 batch 的模型计算。

假设总共 8 张 GPU、一卡一进程。采用纯数据并行时，这 8 个 rank 可以处理 8 份不同 batch。改为每 4 张 GPU 协作计算一份 batch，就组成两个 TP 组：

| 协作组及其输入 | TP rank 0 | TP rank 1 | TP rank 2 | TP rank 3 |
| --- | --- | --- | --- | --- |
| TP 组 0：batch 0 | GPU 0 | GPU 1 | GPU 2 | GPU 3 |
| TP 组 1：batch 1 | GPU 4 | GPU 5 | GPU 6 | GPU 7 |

**每行的四张卡共同处理同一批样本，两行处理不同的样本。** 每份 batch 都可以包含多条样本。例如 batch 0 包含样本①②③，batch 1 包含样本④⑤⑥，那么这一步合计处理 6 条样本。

每个 TP 组在逻辑上对应一份模型的计算，其中各 rank 分担层内运算。组合 FSDP 时，参数存储还会沿数据并行维度继续分片；逻辑上的模型副本与每张卡实际保存多少参数是两个不同概念。

### 6.3.2 从总卡数推导全局 batch size

先确定“有多少张卡”和“几张卡协作处理一份 batch”，再计算“多少组能处理不同数据”：

- 并行大小：
  - $N$：`world_size`，总进程数；一卡一进程时等于总 GPU 数。
  - $T$：TP size，每个 TP 组中协作计算的进程数。
  - $D$：DP size，独立处理不同数据的 TP 组数量。
- 数据量：
  - $B$：每份 batch 的样本数，即本章 DataLoader 的 `batch_size`；一个 TP 组共同处理这 $B$ 条样本。
  - $G$：一次优化器更新包含的不同样本数，即全局 batch size。

只组合 DP 与 TP，并且总进程数能被 TP size 整除时，每 $T$ 个进程组成一个 TP 组，因此组数为：

$$
D = N / T
$$

例如共有 8 张 GPU，每 4 张协作，就能组成 2 个处理不同数据的组，即 $D=8/4=2$。这也等价于总进程数关系 `N = D × T`。

每组再处理 $B$ 条样本。在无梯度累积、各组 batch 大小相同的条件下：

**全局 batch size = 处理不同数据的组数 × 每组的样本数。**

$$
G = D\times B
$$

沿用上面的例子，每组处理 3 条样本，则 $G=2\times3=6$。同组四张卡协作计算这 3 条样本，数据量只计一次。

所以，选定总进程数 $N$ 和 TP size $T$ 后，就确定了 DP size $D$；再选定每组 batch size $B$，才能确定全局 batch size $G$。固定 $N$ 和 $B$ 时，增加 TP size 会减少处理不同数据的组数，全局 batch 随之减少。实际训练也可以调整每组 batch 或通过梯度累积改变一次更新的数据量。

### 6.3.3 DeviceMesh 描述分组关系

前面两个 TP 组分别处理 batch 0 和 batch 1。在 DP＋TP 训练中，它们是同一个模型的数据并行副本，需要把两份 batch 产生的梯度汇总起来，共同更新模型参数。这就需要在不同 TP 组之间建立通信关系。

先以 DDP＋TP 为例。假设某层权重沿 TP 维度分成 `W0`、`W1`、`W2`、`W3` 四份，两组各保存一套相同的分片：

| 数据副本及其输入 | TP rank 0 | TP rank 1 | TP rank 2 | TP rank 3 |
| --- | --- | --- | --- | --- |
| TP 组 0：batch 0 | GPU 0：W0 | GPU 1：W1 | GPU 2：W2 | GPU 3：W3 |
| TP 组 1：batch 1 | GPU 4：W0 | GPU 5：W1 | GPU 6：W2 | GPU 7：W3 |

这里的 **TP 组编号**区分两组协作设备；**TP rank** 是进程在各自组内的编号。因此，GPU 0 和 GPU 4 分别属于 TP 组 0 和 TP 组 1，但它们的组内编号都是 TP rank 0，保存的都是 `W0`。

反向计算时，GPU 0 得到 batch 0 对 `W0` 的梯度，GPU 4 得到 batch 1 对 `W0` 的梯度。两者归约这两份梯度，再使用相同的归约结果更新各自的 `W0`，就能使两个数据副本的对应参数保持一致。`W1`、`W2`、`W3` 也分别在 GPU 1 与 5、GPU 2 与 6、GPU 3 与 7 之间同步。

因此，表格中的通信关系分为两个方向：

- **每一行是一个 TP 组**：各 rank 分担层内计算，共同处理同一份 batch。
- **每一列是一个 DP 通信组**：各 rank 对应相同的 TP 参数分片，汇总不同 batch 的梯度贡献。

这个布局有 2 个 TP 组，以及 4 个各含 2 个 rank 的 DP 通信组。DP size 为 2，表示有两份模型计算处理不同数据，也等于每个 DP 通信组的大小。

组合 FSDP＋TP 时，同一列所对应的 TP 参数分片会进一步沿 DP 维度切分。例如 `W0` 由 GPU 0 和 GPU 4 分片保存，计算前在两者之间聚合，反向时归约并分片梯度。两种组合中，每一列都负责同一个 TP 参数部分，具体的存储与通信方式由数据并行实现决定。

DeviceMesh 将进程组织成带维度名称的网格，并提供相应的通信组。对于上面的例子，网格形状为 `(2, 4)`，维度名称为 `("dp", "tp")`。

- `mesh["tp"]`：当前 rank 所在行的一维子网格，负责同一模型计算内部的协作。
- `mesh["dp"]`：当前 rank 所在列的一维子网格，对应相同 TP 分片位置上的不同数据副本。

固定总卡数时，增大 TP size 会缩小每个 DP 通信组，同时引入更多层内协作。总通信成本取决于矩阵大小、布局和互连，需要把 DP 与 TP 两个维度一起评估。

定义 mesh 后，还要把子网格传给相应的并行 API，才会建立该维度上的参数和计算行为。当前第六章脚本将 `mesh["tp"]` 传给 TP API，并用 DP 坐标配置 sampler；DP 参数同步由第七章进一步接入。本章当前训练主线采用一个 TP 组，即 $D=1$。

## 6.4 本章代码详解：从设备分组到模块计划

完整脚本和配图都在本章目录：

```text
06-tensor-parallel/
├── train_llm.py       # mesh、TP/SP 计划、数据、训练循环和检查点
└── images/           # 矩阵分片图与历史实验曲线
```

以下主线解释当前脚本已经使用的布局；6.5 从基础 TP 过渡到脚本实际启用的 Sequence Parallel；6.7 单独给出尚未写入脚本的 Loss Parallel 扩展示例。当前脚本的初始化和工程配套尚有待修正部分，具体见 6.9；下面命令说明现有入口和参数，运行前的兼容性核对集中在 6.9。

启动器参数沿用[第 2 章](../02-distributed-data-parallel/README.md)。本章的单节点命令让所有可见 GPU 组成一个 TP 组，现有脚本仅提供 CUDA 路径：

- 模型与数据：
  - `--model-name`：模型配置和分词器来源；脚本使用 `from_config` 创建模型。
  - `--dataset-name`：训练数据集；示例使用 Alpaca 的 `text` 列。
  - `--seq-length`：切块后的 token 序列长度；历史示例取 1024。
- 训练与记录：
  - `--batch-size`：每个进程读到的 batch 大小；同一 TP 组读的是同一批样本，因此也等于每组 batch 大小。
  - `--num-epochs`：总训练轮数。
  - `--experiment-name`：开启检查点保存和自动恢复；`--log-freq` 控制日志间隔。
- 环境：
  - `CUDA_VISIBLE_DEVICES`：本进程可见的 GPU；这里开放 8 张卡。
  - `HF_HOME`：Hugging Face 文件与缓存根目录；例子取仓库的 `.cache`。
  - `OMP_NUM_THREADS`：每个进程的 OpenMP 线程数；这里先限制为 1。

```bash
cd 06-tensor-parallel
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 HF_HOME=../.cache OMP_NUM_THREADS=1 \
torchrun --standalone --nproc-per-node=8 train_llm.py \
  --model-name meta-llama/Llama-3.1-8B \
  --dataset-name tatsu-lab/alpaca \
  --experiment-name tp-llama-8b \
  --batch-size 16 --seq-length 1024 --num-epochs 1 --log-freq 10
```

这个模型需要相应访问权限和可用的配置、分词器文件。脚本指定了 `attn_implementation="flash_attention_2"`，运行环境还需具备与设备、PyTorch 和 Transformers 相容的 FlashAttention 2。切换 GPU 数量时，需同时满足模型维度约束，见 6.4.4。

### 6.4.1 建立二维 mesh 并选择 TP 通信组

脚本完成进程组初始化后，按“每个节点的全部 GPU 组成一个 TP 组”的方式建立 mesh：

```python
gpus_on_node = torch.cuda.device_count()  # 本节点可见 GPU 数
num_nodes = world_size // gpus_on_node  # 均匀节点布局下的节点数
mesh = dist.device_mesh.init_device_mesh(
    "cuda",  # 使用 CUDA 设备
    (num_nodes, gpus_on_node),  # mesh_shape：依次指定 DP size 和 TP size
    mesh_dim_names=("dp", "tp"),  # 为两个逻辑维度命名
)
```

第二个参数 `mesh_shape` 指定逻辑网格各维度的大小，`mesh_dim_names` 按相同顺序为维度命名。这里选择的布局是**节点内做 TP，节点间安排数据并行**，主要考虑通信速度：TP 在每层计算中频繁交换激活、归约结果，将 TP 组放在具有 NVLink/NVSwitch 等高速互连的节点内部，可以让这些通信使用节点内互连。[PyTorch 官方教程](https://docs.pytorch.org/tutorials/intermediate/TP_tutorial.html)也采用节点内 TP 的组织方式。

在各节点卡数一致、一卡一进程、同节点全局 rank 连续排列的前提下：

- **TP size＝`gpus_on_node`**：同一节点的 GPU 协作处理一份 batch。
- **DP size＝`world_size // gpus_on_node`**：每个节点对应一份模型计算副本，不同节点处理不同 batch。

例如两节点各 4 卡，得到 `(2, 4)`：每个节点形成一个四卡 TP 组，两组分别处理不同 batch。上面的单节点八卡命令则得到 `(1, 8)`，八张卡共同处理一份 batch，DP size 为 1。

这是当前代码选择的分组策略。单机八卡也可以配置为前文的 `(2, 4)`，具体选择取决于模型、显存、batch 和实际互连；逻辑网格的形状由程序指定。

后续 `parallelize_module` 使用 `mesh["tp"]` 在组内执行 TP。当前脚本已接入 TP，多个 TP 组之间的 DP/FSDP 同步由第七章进一步实现。

### 6.4.2 建立 Llama 模型与参数布局

脚本先读取配置，再通过 `AutoModelForCausalLM.from_config` 在目标 GPU 上创建 BF16 模型，随后调用 TP API。这里按配置创建的是随机模型，未加载 Hub 上的预训练权重。与第四章的 meta 路径相比，这份现有实现会先产生完整参数的初始化显存占用。

TP 计划中的键是模型的子模块路径，例如 `self_attn.q_proj`。`parallelize_module` 按计划将参数表示为 DTensor，并为模块输入、输出安装布局转换逻辑。计划决定三件事：参数如何存放、输入按什么布局解释、输出需要什么布局。

`Shard(dim)` 表示沿全局张量的某个维度分片，`Replicate()` 表示各 rank 保存相同完整值。DTensor 保留全局形状和布局信息；普通 Tensor 只包含本地数据。在 `use_local_output=True` 时，输出转为本地 Tensor，后续代码就必须按局部形状处理它。

### 6.4.3 Attention：按 head 分工，再归约输出

Llama 的一个 decoder block 先做归一化，再进入 Attention，然后通过残差连接回到主干。Attention 内部依次涉及 Q/K/V 投影、位置编码、注意力计算和输出投影。

Q/K/V 投影使用 Colwise，将输出特征分给各 rank。以 Q 为例，输出特征通常可理解为 `num_attention_heads × head_dim`，按完整 head 分片后，每张卡处理一部分注意力头；K/V 对应 `num_key_value_heads`，分组查询注意力中的 Q 与 KV 分组关系需要保持一致。

各 rank 用自己负责的 Q/K/V heads 计算注意力，保留这些 heads 的输出。随后 `o_proj` 使用 Rowwise：输入沿 head 拼成的特征维度分片，各 rank 算出对同一 hidden 输出的部分贡献，再按 6.2.3 归约。

下面是去掉 Sequence Parallel 布局转换后的基础计划，用于对应矩阵推导；6.5 给出当前脚本使用的完整 block 计划：

```python
attention_plan = {
    "self_attn.q_proj": tp.ColwiseParallel(),  # 按 Q 输出特征分片
    "self_attn.k_proj": tp.ColwiseParallel(),  # 按 K 输出特征分片
    "self_attn.v_proj": tp.ColwiseParallel(),  # 按 V 输出特征分片
    "self_attn.o_proj": tp.RowwiseParallel(),  # 归约各 head 的输出贡献
}
```

基础计划的 `o_proj` 输出在 TP 组内复制。当前脚本额外设置 `output_layouts=Shard(1)`，让结果以序列分片形式返回残差主干。

### 6.4.4 MLP：局部门控计算与 down projection

Llama 的 MLP 使用门控结构。省略 bias，其计算可以写为：

$$
U = \operatorname{SiLU}(XW_{gate})\odot(XW_{up})
$$

$$
Y = UW_{down}
$$

`gate_proj` 和 `up_proj` 都把 hidden 特征投影到 intermediate 特征。两者使用相同方式的 Colwise 分片，各 rank 在本地完成 SiLU 和对应元素的乘法，得到 intermediate 特征的一部分。`down_proj` 使用 Rowwise 消费这些分片，再归约回 hidden 特征。

```python
mlp_plan = {
    "mlp.gate_proj": tp.ColwiseParallel(),  # 切分门控分支的 intermediate 特征
    "mlp.up_proj": tp.ColwiseParallel(),  # 与 gate 使用对应的特征分片
    "mlp.down_proj": tp.RowwiseParallel(),  # 汇总各 intermediate 分片的贡献
}
```

这份 Llama 计划按完整 head 和均匀特征分片组织。选择 TP size 时，应确保 attention heads、KV heads、hidden size 和 intermediate size 能按所用 TP 大小切分；启用 SP 时还要检查序列长度。特别是 KV heads 较少的 GQA 模型，TP 大小不能只根据 GPU 数量决定。

## 6.5 Sequence Parallel：让主干激活按序列分片

### 6.5.1 Norm 权重复制，token 激活分片

基础 TP 的 Attention 和 MLP 可以拆分大矩阵，但其边界激活常常仍在各 rank 上复制。对于形状为 $[B,S,H]$ 的激活，序列越长，复制的开销越大。

RMSNorm 对每个 token 的 hidden 向量独立归一化，因此可以让不同 rank 负责不同 token 位置：本地激活形状为 $[B,S/T,H]$，每个 token 的 hidden 特征仍完整。Norm 的权重形状为 $[H]$，在 TP 组内保持复制；反向时，其梯度需要汇总不同 token 分片的贡献，由 DTensor 的求导与布局规则处理。

[`SequenceParallel()`](https://docs.pytorch.org/docs/2.8/distributed.tensor.parallel.html#torch.distributed.tensor.parallel.SequenceParallel) 默认按维度 1 切分输入和输出，并默认返回 DTensor。这里的“序列并行”用于 Norm、残差主干等位置的激活分片；Attention 入口会恢复完整序列，随后按 head 分工。这与把 Attention 的长上下文计算本身跨设备拆分的上下文并行是不同的执行安排。

### 6.5.2 一个 block 内的布局流转

当前脚本在两次 Norm 和残差路径上保持序列分片。一个 block 的逻辑流转如下：

```text
序列分片 [B,S/T,H]
  → RMSNorm：本地 token，完整 hidden
  → Attention 输入：all-gather 恢复 [B,S,H]
  → Q/K/V：Colwise，按 heads 分工计算 Attention
  → O projection：Rowwise，reduce-scatter 回到 [B,S/T,H]
  → 残差相加：相同序列分片相加
  → RMSNorm：继续处理本地 token
  → MLP 输入：all-gather 恢复 [B,S,H]
  → gate/up：Colwise，本地 SiLU 与逐元素乘法
  → down：Rowwise，reduce-scatter 回到 [B,S/T,H]
  → 残差相加：输出仍为序列分片
```

这是布局的逻辑顺序。实现中，输入重分布由 `PrepareModuleInput` 的入口 hook 发起，Rowwise 输出的归约与分片由输出布局触发；它们发生在实际模块调用中。

### 6.5.3 当前脚本的完整 block 计划

下面保留完整配置，便于对照每个子模块的作用：

```python
for layer in model.model.layers:  # 遍历 decoder blocks
    tp.parallelize_module(
        layer,
        mesh["tp"],  # 所有布局都相对于当前 TP 组
        {
            "input_layernorm": tp.SequenceParallel(),  # Norm 激活沿序列分片
            "self_attn": tp.PrepareModuleInput(
                input_kwarg_layouts={"hidden_states": Shard(1)},  # 入口的实际布局
                desired_input_kwarg_layouts={"hidden_states": Replicate()},  # 聚合完整序列
            ),
            "self_attn.q_proj": tp.ColwiseParallel(),  # 按 Q heads 切分
            "self_attn.k_proj": tp.ColwiseParallel(),  # 按 KV heads 切分
            "self_attn.v_proj": tp.ColwiseParallel(),
            "self_attn.o_proj": tp.RowwiseParallel(output_layouts=Shard(1)),  # 归约并按序列分发
            "post_attention_layernorm": tp.SequenceParallel(),
            "mlp": tp.PrepareModuleInput(
                input_layouts=Shard(1),  # MLP 通过位置参数接收序列分片
                desired_input_layouts=Replicate(),  # 恢复完整序列再做投影
            ),
            "mlp.gate_proj": tp.ColwiseParallel(),
            "mlp.up_proj": tp.ColwiseParallel(),
            "mlp.down_proj": tp.RowwiseParallel(output_layouts=Shard(1)),
        },
    )
```

`input_layouts` 描述输入目前是什么布局，`desired_input_layouts` 描述模块计算前需要什么布局。布局不同就需要重分布；在这里，从序列分片到复制布局对应 all-gather。

Attention 使用 `input_kwarg_layouts`，因为 Llama 通过 `hidden_states=...` 传入输入；MLP 使用 `input_layouts`，因为它接收位置参数。这里需要与模型真实的调用签名一致。

### 6.5.4 全局位置编号与局部张量形状

模型入口的 token 序列仍是完整的 $[B,S]$。Embedding 之后激活变为序列分片，但 Attention 会重新看到完整序列。位置编码因此需要对应全局 token 位置。当前脚本在每次取 batch 后显式传入：

```python
batch["position_ids"] = torch.arange(
    0, args.seq_length, device=device, dtype=torch.long  # 完整序列的位置编号
).unsqueeze(0)
```

这个写法假设每个样本恰好有 `args.seq_length` 个 token。Transformers 中位置编码、mask、cache position 和 reshape 的处理会随版本变化，完整位置编号只是该适配的一部分。Q/K/V 默认返回本地 Tensor，相关 reshape 也必须与本地 heads 数兼容。当前脚本与仓库固定依赖的核对项集中在 6.9。

## 6.6 Embedding 与输出层：连接序列分片主干

### 6.6.1 Embedding 的权重和输出分别沿什么维度切分

Embedding 权重形状为 $[V,H]$，其中 $V$ 是词表大小。本例选择 `ColwiseParallel`，每个 rank 保存所有 token 对应的部分 hidden 特征，权重分片形状为 $[V,H/T]$。

| 阶段 | 本地数据形状 | 含义 |
| --- | --- | --- |
| token 输入 | `[B,S]` | TP 组内相同的 token ID |
| 本地 embedding 查表结果 | `[B,S,H/T]` | 完整序列的部分 hidden 特征 |
| 重分布后的输出 | `[B,S/T,H]` | 部分 token 的完整 hidden 特征 |

当前脚本使用：

```python
tp.parallelize_module(
    model,
    mesh["tp"],
    {"model.embed_tokens": tp.ColwiseParallel(output_layouts=Shard(1))},  # 输出沿序列分片
)
```

Embedding 内部的特征分片需要重分布为序列分片，才与后续 `SequenceParallel` 对接。`Shard(1)` 描述的是**输出激活**的序列维度，不会把 Embedding 的权重切分方向改为序列维度。

作为基础 TP 的布局对照，输出若设为 `Replicate()`，会聚合完整的 $[B,S,H]$ 激活。当前启用 SP 的脚本选择 `Shard(1)`。

### 6.6.2 最终 Norm 与 LM Head

Llama 主干末尾仍输出序列分片，最终 Norm 继续使用 `SequenceParallel`。LM Head 将 hidden 投影到词表，因此使用 Colwise 时，权重按词表输出维度切分。

```python
tp.parallelize_module(
    model,
    mesh["tp"],
    {
        "model.norm": tp.SequenceParallel(),  # 保持序列分片
        "lm_head": tp.ColwiseParallel(
            input_layouts=Shard(1),  # 入口激活沿序列分片
            output_layouts=Replicate(),  # 当前脚本聚合完整词表 logits
        ),
    },
)
```

`input_layouts=Shard(1)` 告诉 Colwise 如何解释收到的激活；该层计算前将输入转换到所需的复制布局。各 rank 随后计算自己的词表 logits，再按 `output_layouts=Replicate()` 聚合。默认 `use_local_output=True`，返回给 Transformers 的是普通完整 Tensor，形状为 $[B,S,V]$，供当前的普通交叉熵使用。

因此，这条路径已经分片 LM Head 的权重和矩阵乘法，但仍在输出端保存完整 logits。下一节保留进一步分片 loss 计算的方案。

## 6.7 Loss Parallel：保留词表分片计算交叉熵（扩展示例）

本节对照**本章当前脚本**给出扩展改动。`train_llm.py` 尚未启用 `loss_parallel()`，也没有对应命令行开关；下面的输出布局与上下文管理器需要成套接入后验证。

### 6.7.1 从完整 logits 到词表分片

logits 的全局形状是 $[B,S,V]$。词表很大时，将完整 logits 聚合到每个 rank 会占用较多显存。Loss Parallel 保留每个 rank 上 $[B,S,V/T]$ 的词表分片，用分布式交叉熵计算同一个全局损失。

交叉熵需要全词表的归一化结果。因此仍然需要跨 rank 归约，例如计算稳定 softmax 所需的最大值、指数和以及目标 token 对应的分数；这些归约避免了把整个 logits 张量聚合到每个 rank。

对照当前脚本，LM Head 的改动为：

```diff
 "lm_head": tp.ColwiseParallel(
     input_layouts=Shard(1),
-    output_layouts=Replicate(),
+    output_layouts=Shard(-1),  # 沿词表维度保留 logits 分片
+    use_local_output=False,  # 返回带全局形状和布局的 DTensor
 ),
```

### 6.7.2 前向损失与反向都需要上下文

只保留分片 logits 还不够，交叉熵和对应的 backward 都要进入 `loss_parallel()` 上下文。对照当前脚本的两个计时块：

```diff
-with timers["forward"]:
+with tp.loss_parallel(), timers["forward"]:  # 启用词表分片上的交叉熵
     outputs = model(**batch)
     del batch

-with timers["backward"]:
+with tp.loss_parallel(), timers["backward"]:  # 同样覆盖该损失的反向
     outputs.loss.backward()
```

在 [PyTorch 2.8 的 `loss_parallel()`](https://docs.pytorch.org/docs/2.8/distributed.tensor.parallel.html#torch.distributed.tensor.parallel.loss_parallel) 中，输入支持类别维度分片的 DTensor logits，标签是 TP 组内复制的类别索引，结果是复制布局的 DTensor loss；暂不支持 label smoothing。`use_local_output=False` 保留了损失计算所需的全局词表信息。

接入 Hugging Face 模型时，还需检查内部的 logits dtype 转换、reshape、标签错位和交叉熵调用是否保持 DTensor 布局，日志中的 loss 读取也需适配 DTensor。这些条件共同决定扩展能否工作，不能仅依据一处 `lm_head` 配置判断已经启用。

## 6.8 数据、训练循环与吞吐量

### 6.8.1 用 DP 坐标选择样本

当前脚本在 TP 计划建立后加载数据、创建 DataLoader。Sampler 的参数是：

```python
sampler = DistributedSampler(
    train_data,
    shuffle=True,
    drop_last=True,
    num_replicas=mesh["dp"].size(),  # 按独立数据副本数分配索引
    rank=mesh["dp"].get_local_rank(),  # 本 rank 在 DP 子组中的坐标
)
```

回到 6.3 的 `(2,4)` 示意，同一行的各 rank 获得相同的 sampler 参数：

| 进程 | TP rank | DP 子组内 rank | sampler 的 num_replicas | sampler 的 rank |
| --- | --- | --- | --- | --- |
| GPU 0–3 | 0–3 | 0 | 2 | 0 |
| GPU 4–7 | 0–3 | 1 | 2 | 1 |

因此一行内的进程生成相同样本索引，不同行生成不同索引。在当前单节点 `(1,T)` 运行中，所有进程都使用 `num_replicas=1, rank=0`，共同读取同一个 batch。数据预处理和采样随机性也需要在组内一致。

数据处理采用分词、拼接、切块，再复制 `input_ids` 为 `labels`。使用 Alpaca 的格式化 `text` 时，Prompt 和 Response 的有效预测位置都参与因果语言模型损失；这里没有 Prompt masking。

### 6.8.2 每个 rank 都执行同一份训练程序

当前循环的核心顺序如下，日志、进度条和检查点逻辑在这里省略：

```python
for state["epoch"] in range(state["epoch"], args.num_epochs):
    batches = iter(dataloader)
    for i_step in range(len(dataloader)):
        batch = next(batches)
        batch = {k: v.to(device=device) for k, v in batch.items()}
        batch["position_ids"] = torch.arange(
            0, args.seq_length, device=device, dtype=torch.long
        ).unsqueeze(0)
        if i_step < state["epoch_step"]:
            continue  # 续训时跳过本 epoch 已完成的 batch
        outputs = model(**batch)  # 各 rank 协作完成 TP/SP 前向
        outputs.loss.backward()  # 计算局部梯度并执行布局所需通信
        optimizer.step()  # 更新本地参数及优化器状态
        lr_scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        state["global_step"] += 1
        state["epoch_step"] += 1
    state["epoch_step"] = 0
```

每个 rank 都调用完整模型的 Python 入口，但 TP 模块实际执行的是自己的局部张量运算。优化器在并行化之后创建，持有 DTensor 参数，按参数的分片或复制布局更新。

当前脚本未调用 `sampler.set_epoch()`，因此每个 epoch 使用相同的打乱次序。

### 6.8.3 按不同数据的数量计算 tokens/s

同一个 token 虽然由 TP 组中的多张卡共同计算，训练数据量只计一次。对于完整 batch、无梯度累积、序列长度为 $S$ 的情况：

$$
\text{tokens per step} = D\times B\times S
$$

当前脚本对应代码为：

```python
tok_per_step = mesh["dp"].size() * args.batch_size * args.seq_length
ms_per_step = sum(t.avg_elapsed_ms() for t in timers.values())
tokens_per_s = 1000 * tok_per_step / ms_per_step
```

以本章单节点 8 卡、每组 batch 16、序列长度 1024 为例，$D=1$，每个完整 step 的数据量为 $1\times16\times1024=16384$ 个输入 token。乘以 `world_size=8` 会把 TP 组内协作的同一批数据重复计数。

脚本的 `LocalTimer` 分别测量取数与传输、前向、反向、更新，并在各阶段前后同步设备。这个 `tokens_per_s` 是按这些阶段耗时之和估算的处理速率，分母不包含所有日志、进度和检查点开销；同步也会影响原本可以重叠的工作。这些耗时来自当前 rank，脚本未进行跨 rank 最大耗时归约。跨运行比较时，应保持相同计时方法。

公式还假设 batch 大小和序列长度固定。当前 DataLoader 未丢弃最后一个不足 batch 的批次，预处理也可能保留不足序列长度的块，因此最后一批和短块需要按实际 token 数核算。完整端到端吞吐应以整个训练窗口的实际数据量与墙钟时间计算。

## 6.9 当前实现的工程边界与检查点

### 6.9.1 与主线原理分开的待完善项

下表列出当前脚本的实现边界，以及复跑时需要核对的条件。

| 项目 | 当前脚本行为 | 运行与解释边界 |
| --- | --- | --- |
| DP＋TP | 建立二维 mesh，按 DP 坐标采样，只对 TP 子网格应用并行计划 | 多节点时没有 DP 梯度同步；本章训练主线按单个 TP 组理解，组合机制见第 7 章 |
| 设备绑定 | 使用 `rank % gpus_on_node`，通信初始化未显式写 backend | 依赖均匀节点布局；应对齐前章的 `LOCAL_RANK` 和显式 NCCL 约定 |
| 模型初始化 | 在 GPU 创建模型、应用 TP，再 `to_empty` 和 `init_weights` | 会先占用完整参数空间；在 Transformers 4.57 中，已有初始化标记可能使再次 `init_weights` 跳过赋值，RoPE buffer 也需核对；不能视为已经验证的分片初始化流程 |
| Attention 实现 | 固定 FlashAttention 2，显式传 `position_ids` | 依赖 FA2 安装及 Llama 的形状、mask、位置编码实现；更换版本需验证 |
| 数据准备 | 训练入口调用 Hub 加载及 `datasets.map`；节点首进程先执行 | 启动阶段仍可能下载和写缓存；应将制品准备独立，训练只读，CPU 并行度按进程预算分配 |
| 采样与短块 | 未调用 `set_epoch`，短文本批次可能留下短块 | 重复 shuffle 次序；短块可能与 collator 和固定位置编号不匹配 |
| Loss Parallel | 默认 LM Head 聚合 logits，普通 loss/backward | 6.7 是完整扩展示例，当前脚本没有启用 |
| 日志与计时 | 每步 `.item()`，各阶段显式同步 | 可观察分阶段耗时，不能据此宣称通信已充分重叠 |

后面的实验图保留原有运行记录；现有材料未提供与当前代码和仓库固定依赖对应的复跑证据。

### 6.9.2 分片检查点与续训状态

当前脚本在指定 `--experiment-name` 后，使用 DCP 保存模型和优化器；全体 rank 参与调用：

```python
DCP.save(
    dict(model=model, optimizer=optimizer),  # DCP 读取对象的 state_dict
    checkpoint_id=exp_dir / "checkpoint",
)
```

模型参数为 DTensor，状态字典保留参数的分布布局。rank 0 另存 `lr_scheduler.pt` 和 `state.json`，进度包括 `epoch`、`epoch_step`、`global_step` 和当前累计 loss。恢复时，全体 rank 调用 `DCP.load`，随后加载调度器与进度，循环跳过已经执行的 batch。

完整续训需要权重、优化器状态、调度器和训练进度共同恢复；随机操作还需要对应的 RNG 状态。当前脚本未保存各 rank RNG，并且直接将新创建的优化器对象交给 `DCP.load`，其状态是否完整恢复需要单独验证。第四章已经采用显式 state-dict 获取、加载和应用的路径，本章尚未同步这部分工程实现。

当前目录创建还使用挂载点判断来选择写入进程。多机版本应明确共享存储约定，以 rank 0 创建公共目录，再用 `barrier` 等待就绪。各节点使用同一容器镜像，模型制品、数据缓存和检查点应在各节点、各容器内映射到相同绝对路径；检查点需要全体参与进程访问同一存储命名空间。

## 6.10 历史实验结果与 API 参考

### 6.10.1 单节点 8×H100 的 Llama 8B 记录

保留原章节的实验配置和两张曲线。原记录使用下面的启动命令；它与 6.4 的参数结构相同，额外将 `HF_HOME` 设为节点本地目录，OpenMP 线程数设为 26：

```bash
HF_HOME=/home/ubuntu/.cache/huggingface OMP_NUM_THREADS=26 \
torchrun --standalone --nproc-per-node=gpu train_llm.py \
  --experiment-name tp-llama-8b \
  --dataset-name tatsu-lab/alpaca --model-name meta-llama/Llama-3.1-8B \
  --log-freq 10 --batch-size 16 --seq-length 1024 --num-epochs 1
```

| 项目 | 原记录或由命令推导的配置 |
| --- | --- |
| GPU | 单节点 8×H100 |
| 模型与数据 | Llama-3.1-8B 配置；Alpaca |
| TP size / DP size | 8 / 1 |
| 每进程读取的 batch | 16；8 个 TP rank 读取相同样本 |
| 全局 batch | 16，无梯度累积 |
| 序列长度 | 1024 |
| 完整 step 的输入 token 数 | 16384 |
| 精度与 Attention | 按现有脚本为 BF16、FlashAttention 2 |
| 输出层路径 | 按现有脚本为完整 logits；图片本身不能证明曾启用 Loss Parallel |
| 其余复现信息 | 原记录未附 H100 显存规格、精确依赖版本、代码提交及原始日志 |

![历史 Llama 8B TP 训练的 running_loss 随 step 下降](images/layout-a.png)

图中 loss 从约 9 下降到 5 以下，说明该记录中的训练损失随更新下降。曲线不单独证明 TP 与单卡数值等价，也不能区分初始化、数据与优化器实现是否完全一致。

![历史 Llama 8B TP 训练的 tokens 每秒随 step 波动](images/layout-b.png)

图中预热后吞吐大致在 1.4 万至 1.6 万 token/s 附近波动。它只反映这份历史运行的计时口径；没有同环境的单卡、FSDP 或其他 TP size 基线，不能从这张图推导加速比。比较不同并行策略时，需要同时记录有效 batch、序列长度、精度、硬件和计时范围。

### 6.10.2 PyTorch 2.8 TP API 速查

下面的布局均相对于传入的一维 TP mesh。默认值用于理解基础行为，当前计划中的显式参数优先。

| API | 参数或计算安排 | 默认输入 → 输出 | 本章用途 |
| --- | --- | --- | --- |
| `parallelize_module` | 按子模块路径应用 ParallelStyle，参数转换为 DTensor | 接收一维 DeviceMesh | 对 embedding、blocks、norm、lm_head 应用计划 |
| `ColwiseParallel` | Linear 沿输出特征切；本例 Embedding 沿 hidden 特征切 | `Replicate()` → `Shard(-1)` | Q/K/V、gate/up、embedding、LM Head |
| `RowwiseParallel` | Linear 沿输入特征切，再归约局部输出贡献 | `Shard(-1)` → `Replicate()` | O/down projection；本章输出改为 `Shard(1)` |
| `SequenceParallel` | 权重复制，Norm 等按序列激活分片计算 | 沿 `sequence_dim=1` 分片 | 两次 block norm 和最终 norm |
| `PrepareModuleInput` | 声明输入布局并转换到期望布局，不分片模块权重 | 由两组 layout 参数指定 | Attention/MLP 入口聚合完整序列 |
| `loss_parallel()` | 类别维度分片上的交叉熵与反向 | 分片 DTensor logits、复制标签 → 复制 DTensor loss | 6.7 扩展示例 |

`ColwiseParallel` 和 `RowwiseParallel` 默认 `use_local_output=True`；`SequenceParallel` 和 `PrepareModuleInput` 默认保留 DTensor。`Shard(dim)` 表示沿张量维度分片，`Replicate()` 表示复制，当前脚本从公开入口 `torch.distributed.tensor` 导入这两个布局对象。

### 6.10.3 进一步阅读

- [PyTorch 2.8 TP API](https://docs.pytorch.org/docs/2.8/distributed.tensor.parallel.html)：ParallelStyle 的参数、默认布局和 loss parallel 限制。
- [PyTorch 官方 TP＋FSDP 教程](https://docs.pytorch.org/tutorials/intermediate/TP_tutorial.html)：从层内矩阵分片到 SP、loss parallel 和二维并行。
- [DeviceMesh 教程](https://docs.pytorch.org/tutorials/recipes/distributed_device_mesh.html)：设备维度、子网格与通信组。
- [Lightning TP 教程](https://lightning.ai/lightning-ai/studios/tensor-parallelism-supercharging-large-model-training-with-pytorch-lightning)：本章两张矩阵分片图的来源。
- [Megatron-LM](https://arxiv.org/abs/1909.08053)：Transformer 中张量并行的设计。
- [Reducing Activation Recomputation in Large Transformer Models](https://arxiv.org/abs/2205.05198)：Sequence Parallel 与激活内存。
- [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783)：数据、张量、上下文和流水线等多维并行在大规模训练中的组合。

FSDP 和 TP 分别决定状态如何跨数据副本分布，以及层内计算如何协作。理解了本章的 TP 分组和布局后，第七章就可以在 DP 子网格上接入 FSDP，把同一 TP 分片位置上的参数进一步分片管理。
