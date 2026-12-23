# Distributed Training on MUSA

面向 MUSA 与 CUDA 的 PyTorch 分布式训练教程，从单卡训练逐步介绍数据并行、状态分片、张量并行和多节点任务启动。每章结合执行原理与示例代码，说明设备分工、通信过程、数据处理以及训练状态的保存与恢复。

教程正在按 MUSA/CUDA 双后端逐章整理。当前第 4 章已提供 `--device cuda|musa`，并完成 MUSA 小模型训练与续训验证；其余章节的支持范围以各章说明和脚本参数为准。

## 1. 阅读顺序

| 章节 | 内容 |
| --- | --- |
| [1. 单 GPU 训练](./01-single-gpu/) | 因果语言模型的数据处理、前向、反向和优化器更新 |
| [2. 数据并行](./02-distributed-data-parallel/) | DDP、进程与设备绑定、数据采样和梯度同步 |
| [3. 任务启动器](./03-job-launchers/) | torchrun 与集群任务启动方式 |
| [4. FSDP2](./04-fully-sharded-data-parallel/) | 参数、梯度和优化器状态分片，混合精度、CPU 卸载和续训 |
| [5. Llama 405B 训练](./05-training-llama-405b/) | 大模型训练中的资源组织与工程示例 |
| [6. 张量并行](./06-tensor-parallel/) | 层内计算分片、DeviceMesh、Sequence Parallel 和损失并行 |
| [7. 二维并行](./07-2d-parallel/) | 将 TP 与 FSDP 组合 |

配套内容：

- [其他框架](./alternative-frameworks/)：基于 PyTorch 的训练框架示例。
- [错误诊断](./diagnosing-errors/)：分布式任务的日志与故障排查。
- [相关主题](./related-topics/)：梯度累积、有效 batch、数据加载和可复现性等。
- [FDE 专题：前线部署工程师知识体系指南](./related-topics/fde/)：从识别业务场景到上线验收、运行维护与交接。

## 2. 获取代码

克隆仓库后，从仓库根目录进入各章：

```bash
git clone https://github.com/WangKangAandy/distributed-training-on-musa.git
cd distributed-training-on-musa
```

每章的 `README.md` 说明原理、运行方式和实现边界，`train_llm.py` 提供对应示例。模型使用 Transformers，数据处理使用 datasets，分布式机制主要通过 PyTorch API 实现。

## 3. 运行环境

训练命令以 Linux/Bash 和相应的 GPU 环境为基础。多节点使用同一容器镜像，并将数据、模型制品及检查点挂载到各节点容器内相同的绝对路径。

### 3.1 MUSA

使用包含匹配版本 `torch` 与 `torch_musa` 的 MUSA 训练环境或容器镜像，并确认其 SDK、通信库与宿主驱动兼容。保留镜像配套的 PyTorch 栈，按章节需要安装其余依赖。仓库 `requirements.txt` 固定了原有 PyTorch 版本，MUSA 环境应根据配套版本选择依赖，避免覆盖已经可用的 `torch`。

已支持设备选择的脚本通过 `--device musa` 运行。第 4 章说明了设备绑定、MCCL 后端、制品准备和训练启动的完整流程。

### 3.2 CUDA

在具备兼容 CUDA 驱动和 PyTorch 运行条件的 Linux 环境中，可创建独立虚拟环境并安装仓库依赖：

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install -U pip setuptools wheel
python -m pip install -r requirements.txt
```

已支持设备选择的脚本通过 `--device cuda` 运行。部分章节使用 FlashAttention 等额外组件，安装要求和版本兼容性以对应章节为准。

### 3.3 制品准备与验证范围

数据集、模型配置、分词器和需要加载的权重应在训练启动前准备好。第 4 章已经提供独立的 `prepare_data.py`；其他章节正在按同一约定整理。

各章分别说明当前代码的实现范围。小模型流程验证用于检查前向、反向、通信和续训；历史实验曲线保留其原有环境信息，不代表所有设备与规模都已复现。

## 4. 许可证

本项目使用 [MIT 许可证](./LICENSE)，保留原有版权与许可声明。
