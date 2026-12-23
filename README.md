<div align="center">

# ⚡ LLM-Pretrain-And-Infra

**承接手写经典 Transformer，深入现代大模型架构（GQA / MLA / RoPE / MoE / SSM）、预训练数据管线与训练系统工程**

![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-RTX%205060%20%2F%204090-76B900?logo=nvidia&logoColor=white)
![uv](https://img.shields.io/badge/Package-uv-DE5FE9)
![Datawhale](https://img.shields.io/badge/hugging--infra-202612%20%E8%BF%9B%E8%A1%8C%E4%B8%AD-1890FF)

[hugging-infra 打卡](#-一hugging-infra-架构与训练打卡) · [预训练工程实战](#-二大模型预训练实战18-章) · [核心接口约定](#-三核心接口约定与依赖方向) · [目录结构](#-四项目目录结构) · [全景路线](#-五个人全景学习路线矩阵)

</div>

---

## 💡 仓库定位

本仓库是 [Transformer 入门实践与底层原理](https://github.com/lizhuofan-curry/Transformer)（经典架构手写 + `7/7` 论文精读）的直接延续，聚焦 **现代 Decoder-only 大模型演进** 与 **预训练系统底层**：

- **主线打卡**：Datawhale [hugging-infra · 大模型架构与训练](https://github.com/datawhalechina/hugging-infra/blob/main/topic_discussion/model_architecture_and_training/intro.md)（`2026-12-13` 开营，`Task 0 ~ Task 6`）；
- **系统实战**：《大模型预训练》1~8 章工业级全链路（环境工程 / 手写 BPE / `datatrove` 清洗去重 / 现代 `MiniLLM` 含 MoE / WSD 稳定性 / `poetry-llm` 从零写诗大模型）；
- **统一代码底座**：根目录通过 `uv` 管理可安装包 `src/minillm/`，双课程笔记、对照实验与大作业共用同一套核心实现，避免按章节复制粘贴模型代码；
- **算力环境**：MacBook Pro 32GB（开发与 CPU 离线验收） + VS Code 远程 SSH 连接拯救者 R9000P RTX 5060（日常 CUDA 实测） + 按需 AutoDL RTX 4090 24GB。

---

## 🧭 一、`hugging-infra` 架构与训练打卡

> 截止时间仅在本表统一维护，如有变动以助教最新公告为准。

| 打卡项 | 截止时间 | 核心主题 | 笔记与代码 | 状态 |
| :---: | :---: | :--- | :--- | :---: |
| **前置任务** | `12-12 20:00` | MHA/GQA/MLA、ReLU/GELU/SwiGLU、五步训练闭环 | [Issue #353](https://github.com/datawhalechina/hugging-infra/issues/353) | ✅ 已完成 |
| **Task 0** | `12-14 12:00` | 解码器主干与训练起点（Next-Token、因果掩码、残差与 RMSNorm） | [task00](./tasks/task00_decoder_backbone/README.md) · [Issue #343](https://github.com/datawhalechina/hugging-infra/issues/343) | ✅ 已完成 |
| **Task 1** | `12-16 12:00` | 注意力表示、位置与访问范围（MHA / GQA / MLA、RoPE、滑动/稀疏访问） | [task01](./tasks/task01_attention/README.md) · [Issue #344](https://github.com/datawhalechina/hugging-infra/issues/344) | ✅ 4.1 + 4.2 已打卡（4.3 进行中） |
| **Task 2** | `12-19 12:00` | 前馈网络、专家容量与稀疏计算（SwiGLU / MoE 路由与负载均衡） | [task02](./tasks/task02_moe/README.md) · [Issue #345](https://github.com/datawhalechina/hugging-infra/issues/345) | ✅ 4.1 已打卡（4.2/4.3 待补） |
| **Task 3** | `12-21 12:00` | SSM 与混合记忆（Mamba / 线性注意力 / Hybrid） | [task03](./tasks/task03_hybrid_memory/README.md) · [Issue #346](https://github.com/datawhalechina/hugging-infra/issues/346) | ✅ 4.1 已打卡（4.2/4.3 待补） |
| **Task 4** | 待公布 | Transformer 局部反向与保存状态 | [task04](./tasks/task04_backward/README.md) · [Issue #347](https://github.com/datawhalechina/hugging-infra/issues/347) | 🔄 进行中 |
| **Task 5** | 待公布 | 计算图、梯度与有效更新（梯度累积 / AMP / 优化器调度） | [task05](./tasks/task05_gradient_update/README.md) · [Issue #348](https://github.com/datawhalechina/hugging-infra/issues/348) | 📅 待开始 |
| **Task 6** | 待公布 | 重算、搬运与驻留策略（Checkpointing / Offload / 显存账本） | [task06](./tasks/task06_memory/README.md) · [Issue #349](https://github.com/datawhalechina/hugging-infra/issues/349) | 📅 待开始 |

---

## 🛠️ 二、《大模型预训练》实战（1~8 章）

> 总览导航：[pretrain/README.md](./pretrain/README.md)

| 模块 | 对应章节 | 核心实践内容 | 状态 |
| :--- | :--- | :--- | :---: |
| [pyproject.toml](./pyproject.toml) · [pretrain](./pretrain/README.md) | 第 1 章 环境与工程入口 | `uv` 依赖管理、`src/minillm` 包骨架、五项接口约定与离线 CPU 测试 | 🔄 进行中 |
| [01_tokenizer](./pretrain/01_tokenizer/README.md) | 第 2 章 分词器 | 手写 `SimpleBPE`、`tokenizers` 训练中文+代码 BBPE、Fertility 对比 | 📝 待开始 |
| [02_data_pipeline](./pretrain/02_data_pipeline/README.md) | 第 3 章 数据工程 | 启发式过滤、`datatrove` 清洗 + MinHash/LSH 去重、文档内块对角掩码 | 📝 待开始 |
| [03_modern_arch](./pretrain/03_modern_arch/README.md) | 第 4 章 现代架构 | RMSNorm、RoPE/YaRN、SwiGLU、GQA/MLA、MoE 与 `MiniLLM` 总装 | 📝 待开始 |
| [04_training_stability](./pretrain/04_training_stability/README.md) | 第 5~6 章 配方与稳定 | Scaling Laws、WSD 调度与退火、QK-Norm、`bf16`、`clip_grad_norm_` 续训 | 📝 待开始 |
| [05_distributed_infra](./pretrain/05_distributed_infra/README.md) | 第 7 章 分布式训练 | `16B/param` 显存账本、DDP / FSDP / ZeRO / TP / PP / EP 与 FP8 | 📝 待开始 |
| [poetry-llm](./poetry-llm/README.md) | **第 8 章 大作业** | 基于《全唐诗》语料从零训练写诗迷你大模型（`5M / 28M / 80M` 候选档位） | 📝 待开始 |

---

## 📐 三、核心接口约定与依赖方向

在开始手写 `src/minillm/` 之前，先统一五项跨模块接口契约：

1. **标签移位**：数据层对长度为 `T + 1` 的词元序列只移位一次，产出 `input_ids` `[B, T]`、`labels` `[B, T]` 与有效目标掩码（忽略位统一为 `-100`）；模型前向与损失函数不再二次移位。
2. **注意力掩码**：布尔注意力掩码中 `True` 表示允许访问、`False` 表示遮蔽；显式测试因果性与全遮蔽行（如全 `PAD` 样本）边界，确保前向与反向无 `NaN`。
3. **模型输出契约**：`MiniLLM` 输入词元索引 `[B, T]`，输出未归一化 `logits` `[B, T, V]`；模型实现不耦合课程目录、数据路径或硬编码设备。
4. **梯度累积与损失归一**：主交叉熵损失按整次参数更新中所有微批次的 **有效目标词元总数** 归一，保证与等价整批训练一致；MoE 负载均衡辅助损失单列记录与加权。
5. **检查点分离**：推理导出权重与可恢复训练包（模型权重、优化器、调度器、步数与随机状态）分离保存，续训前须通过连续两步与重载续训的一致性测试。

**依赖方向**：`tasks/`、`pretrain/`、`experiments/`、`poetry-llm/` 与 `tests/` 均 **单向依赖** `src/minillm/`，章节笔记目录之间不互相 `import`。

---

## 📁 四、项目目录结构

<details>
<summary>点击展开完整目录树</summary>

```text
LLM-Pretrain-And-Infra/
├── pyproject.toml                  # uv 环境与可安装包 minillm 声明
├── src/
│   └── minillm/                    # 核心可复用实现（双课程与大作业统一底座）
│       ├── __init__.py
│       ├── model/                  # Decoder-only 主干、注意力、位置编码、FFN/MoE
│       ├── data/                   # 分词、批次移位、有效目标掩码与打包工具
│       └── training/               # 损失归一、梯度累积、调度器与断点续训
├── tasks/                          # Datawhale hugging-infra 打卡目录（Task 0 ~ Task 6）
│   ├── task00_decoder_backbone/    # Task 0 · Issue #343
│   ├── task01_attention/           # Task 1 · Issue #344（KV 表示 + 位置与访问范围）
│   ├── task02_moe/                 # Task 2 · Issue #345
│   ├── task03_hybrid_memory/       # Task 3 · Issue #346
│   ├── task04_backward/            # Task 4 · Issue #347
│   ├── task05_gradient_update/     # Task 5 · Issue #348
│   └── task06_memory/              # Task 6 · Issue #349
├── pretrain/                       # 《大模型预训练》1~7 章课程索引与笔记
│   ├── README.md
│   ├── 01_tokenizer/
│   ├── 02_data_pipeline/
│   ├── 03_modern_arch/
│   ├── 04_training_stability/
│   └── 05_distributed_infra/
├── experiments/                    # 可复现对照实验（双课程与打卡共用）
│   └── README.md
├── poetry-llm/                     # 第 8 章大作业：从零训练写诗迷你大模型
│   └── README.md
├── tests/                          # 离线 CPU 单元测试与边界验收
│   └── README.md
├── .gitignore
└── README.md
```

</details>

---

## 🗺️ 五、个人全景学习路线矩阵

> 个人主页总览：[lizhuofan-curry](https://github.com/lizhuofan-curry)

| 阶段 | 仓库 | 核心学习内容 | 状态 |
| :---: | :--- | :--- | :---: |
| **阶段一** | [Transformer](https://github.com/lizhuofan-curry/Transformer) | 经典架构手写实践、训练闭环与 `7/7` 奠基论文精读 | ✅ 已收官 |
| **阶段二** | **LLM-Pretrain-And-Infra**（本仓库） | 现代大模型架构（GQA/MLA/RoPE/MoE/SSM）、反向/显存与预训练全链路 | 🔄 进行中 |
| **阶段三** | `LLM-PostTrain-And-Inference` | SFT / LoRA / QLoRA + PPO / DPO / GRPO + vLLM 量化、投机解码与压测 | 📅 规划中 |
| **视觉支线** | `Diffusion-And-GAN` | GAN → DDPM / DDIM / CFG → LDM → DiT / Flow Matching | 📅 独立选学 |
| **核心算法项目** | `Search-Agent-RL` & `QShop-VL` | 多轮检索 RL Agent 与多模态电商相关性排序（SFT + CS/J 双分支 DPO） | 📅 规划中 |
| **Agent 工程实践** | `LLM-FullStack-Journey` & `DevMate` | FastAPI + RAG + LangGraph + MCP / 工具与沙箱评测工程 | 📅 规划中 |
