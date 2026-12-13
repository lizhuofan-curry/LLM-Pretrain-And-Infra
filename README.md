<div align="center">

# ⚡ LLM-Pretrain-And-Infra

**承接手写经典 Transformer，深入现代大模型架构（GQA / MLA / RoPE / MoE / SSM）、预训练数据管线与训练系统工程**

![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-RTX%205060%20%2F%204090-76B900?logo=nvidia&logoColor=white)
![uv](https://img.shields.io/badge/Package-uv-DE5FE9)
![Datawhale](https://img.shields.io/badge/hugging--infra-202612%20%E8%BF%9B%E8%A1%8C%E4%B8%AD-1890FF)

[hugging-infra 打卡](#-一hugging-infra-架构与训练打卡) · [预训练工程实战](#-二大模型预训练实战18-章) · [目录结构](#-三项目目录结构) · [全景路线](#-四个人全景学习路线矩阵)

</div>

---

## 💡 仓库定位

本仓库是 [Transformer 入门实践与底层原理](https://github.com/lizhuofan-curry/Transformer)（经典架构手写 + `7/7` 论文精读）的直接延续，聚焦 **现代 Decoder-only 大模型演进** 与 **预训练系统底层**：

- **主线打卡**：Datawhale [hugging-infra · 大模型架构与训练](https://github.com/datawhalechina/hugging-infra/blob/main/topic_discussion/model_architecture_and_training/intro.md)（`2026-12-13` 开营，`Task 0 ~ Task 6`）；
- **系统实战**：《大模型预训练》1~8 章工业级全链路（手写 BPE / `datatrove` 清洗去重 / 现代 `MiniLLM` 含 MoE / WSD 稳定性 / `poetry-llm` 从零写诗大模型）；
- **算力环境**：MacBook Pro 32GB（便携验证） + VS Code 远程 SSH 连接拯救者 R9000P RTX 5060（日常实验） + 按需 AutoDL RTX 4090 24GB。

---

## 🧭 一、`hugging-infra` 架构与训练打卡

| 打卡项 | 截止时间 | 核心主题 | 笔记与代码 | 状态 |
| :---: | :---: | :--- | :--- | :---: |
| **前置任务** | `12-12 20:00` | MHA/GQA/MLA、ReLU/GELU/SwiGLU、五步训练闭环 | [Issue #353](https://github.com/datawhalechina/hugging-infra/issues/353) | ✅ 已完成 |
| **Task 0** | `12-14 12:00` | 解码器主干与训练起点（Next-Token、因果掩码、残差与 RMSNorm） | [task00](./tasks/task00_decoder_backbone/README.md) · [Issue #343](https://github.com/datawhalechina/hugging-infra/issues/343) | 📝 进行中 |
| **Task 1** | `12-16 12:00` | 注意力表示、位置与访问范围（GQA / MLA / RoPE / 稀疏访问） | [task01](./tasks/task01_attention_kv_compression/README.md) · [task02](./tasks/task02_position_and_long_context/README.md) · [Issue #344](https://github.com/datawhalechina/hugging-infra/issues/344) | 📅 待开始 |
| **Task 2** | `12-19 12:00` | 前馈网络、专家容量与稀疏计算（SwiGLU / MoE 路由与负载均衡） | [task03](./tasks/task03_moe_sparsity/README.md) · [Issue #345](https://github.com/datawhalechina/hugging-infra/issues/345) | 📅 待开始 |
| **Task 3** | `12-21 12:00` | SSM 与混合记忆（Mamba / 线性注意力 / Hybrid） | [task04](./tasks/task04_ssm_hybrid_memory/README.md) · [Issue #346](https://github.com/datawhalechina/hugging-infra/issues/346) | 📅 待开始 |
| **Task 4** | 待公布 | Transformer 局部反向与保存状态 | [task05](./tasks/task05_transformer_backward/README.md) | 📅 待开始 |
| **Task 5** | 待公布 | 计算图、梯度与有效更新（梯度累积 / AMP / 优化器调度） | [task06](./tasks/task06_gradient_and_update/README.md) | 📅 待开始 |
| **Task 6** | 待公布 | 重算、搬运与驻留策略（Checkpointing / Offload / 显存账本） | [task07](./tasks/task07_recompute_offload_memory/README.md) | 📅 待开始 |

---

## 🛠️ 二、《大模型预训练》实战（1~8 章）

> 总览导航：[pretrain/README.md](./pretrain/README.md)

| 模块 | 对应章节 | 核心实践内容 | 状态 |
| :--- | :--- | :--- | :---: |
| [01_tokenizer](./pretrain/01_tokenizer/README.md) | 第 2 章 分词器 | 手写 `SimpleBPE`、`tokenizers` 训练中文+代码 BBPE、Fertility 对比 | 📝 待开始 |
| [02_data_pipeline](./pretrain/02_data_pipeline/README.md) | 第 3 章 数据工程 | 启发式过滤、`datatrove` 清洗 + MinHash/LSH 去重、文档内块对角掩码 | 📝 待开始 |
| [03_modern_arch](./pretrain/03_modern_arch/README.md) | 第 4 章 现代架构 | RMSNorm、RoPE/YaRN、SwiGLU、GQA/MLA、MoE 与 `MiniLLM` 总装 | 📝 待开始 |
| [04_training_stability](./pretrain/04_training_stability/README.md) | 第 5~6 章 配方与稳定 | Scaling Laws、WSD 调度与退火、QK-Norm、bf16、`clip_grad_norm_` 续训 | 📝 待开始 |
| [05_distributed_infra](./pretrain/05_distributed_infra/README.md) | 第 7 章 分布式训练 | `16B/param` 显存账本、DDP / FSDP / ZeRO / TP / PP / EP 与 FP8 | 📝 待开始 |
| [poetry-llm](./poetry-llm/README.md) | **第 8 章 大作业** | 基于《全唐诗》语料从零训练写诗迷你大模型（`5M / 28M / 80M` 三档） | 📝 待开始 |

---

## 📁 三、项目目录结构

<details>
<summary>点击展开完整目录树</summary>

```text
LLM-Pretrain-And-Infra/
├── tasks/                           # Datawhale hugging-infra 打卡目录（Task 0 ~ Task 6）
│   ├── task00_decoder_backbone/
│   ├── task01_attention_kv_compression/
│   ├── task02_position_and_long_context/
│   ├── task03_moe_sparsity/
│   ├── task04_ssm_hybrid_memory/
│   ├── task05_transformer_backward/
│   ├── task06_gradient_and_update/
│   └── task07_recompute_offload_memory/
├── pretrain/                        # 《大模型预训练》1~7 章分模块实战
│   ├── README.md
│   ├── 01_tokenizer/
│   ├── 02_data_pipeline/
│   ├── 03_modern_arch/
│   ├── 04_training_stability/
│   └── 05_distributed_infra/
├── poetry-llm/                      # 第 8 章大作业：从零训练写诗迷你大模型
│   └── README.md
├── .gitignore
└── README.md
```

</details>

---

## 🗺️ 四、个人全景学习路线矩阵

> 个人主页总览：[lizhuofan-curry](https://github.com/lizhuofan-curry)

| 阶段 | 仓库 | 核心学习内容 | 状态 |
| :---: | :--- | :--- | :---: |
| **阶段一** | [Transformer](https://github.com/lizhuofan-curry/Transformer) | 经典架构手写实践、训练闭环与 `7/7` 奠基论文精读 | ✅ 已收官 |
| **阶段二** | **LLM-Pretrain-And-Infra**（本仓库） | 现代大模型架构（GQA/MLA/RoPE/**MoE**/SSM）、反向/显存与预训练全链路 | 🔄 进行中 |
| **阶段三** | `LLM-PostTrain-And-vLLM` | SFT / LoRA / QLoRA + PPO / GRPO / DPO + vLLM 投机解码、量化与压测上线 | 📅 2027-01 |
| **视觉支线** | `Diffusion-And-GAN` | Vanilla GAN / DCGAN / WGAN-GP → DDPM / DDIM / CFG → LDM → DiT / Flow Matching | 📅 独立专题 |
| **综合实战** | `ShanYang-Doctor` & `QShop-VL` | 垂直领域大模型与多模态视觉大模型端到端项目 | 📅 2027-02 |
| **阶段四** | `AI-Agent-Engineering` | FastAPI + RAG（GraphRAG/Agentic RAG）+ LangGraph + MCP & Agent Skills | 📅 2027 春季 |
