# LLM Pretrain And Infra

> **仓库定位**：现代大模型架构与预训练实践。承接 [Transformer 入门实践与底层原理](https://github.com/lizhuofan-curry/Transformer)，从经典 Encoder-Decoder 走向现代 Decoder-only 大模型（LLaMA / Qwen / DeepSeek），并深入训练系统底层。

学习资料：

- Datawhale [hugging-infra · 大模型架构与训练](https://github.com/datawhalechina/hugging-infra/blob/main/topic_discussion/model_architecture_and_training/intro.md)（2026-12-13 开营，7 项打卡）
- 训练营《大模型预训练》（BPE 分词器、数据工程、Scaling Laws、训练稳定性、分布式训练）
- 新版《动手学深度学习》 [zh.d2l.ai](https://zh.d2l.ai/)（自动求导、优化算法等底层对照）

---

## 一、hugging-infra 打卡任务导航

| 序号 | 打卡任务 | 时间窗口 | 核心内容 | 笔记 | 状态 |
| :---: | :--- | :--- | :--- | :--- | :---: |
| 01 | 注意力表示与 KV 压缩 | 12/13 ~ 12/14 | MHA / GQA / MLA、KV Cache 结构对比 | [task01](./tasks/task01_attention_kv_compression/README.md) | 📝 待开始 |
| 02 | 位置、访问范围与长上下文 | 12/14 ~ 12/17 | RoPE、滑动窗口与稀疏注意力 | [task02](./tasks/task02_position_and_long_context/README.md) | 📝 待开始 |
| 03 | MoE 容量扩展与稀疏化 | 12/17 ~ 12/20 | SwiGLU、MoE 路由与负载均衡损失 | [task03](./tasks/task03_moe_sparsity/README.md) | 📝 待开始 |
| 04 | SSM 与混合记忆 | 12/20 ~ 12/22 | 线性注意力、递推状态与混合记忆 | [task04](./tasks/task04_ssm_hybrid_memory/README.md) | 📝 待开始 |
| 05 | Transformer 局部反向与保存状态 | 12/22 ~ 12/25 | 自动求导、Attention 局部反向推导 | [task05](./tasks/task05_transformer_backward/README.md) | 📝 待开始 |
| 06 | 计算图、梯度与有效更新 | 12/25 ~ 12/28 | 梯度累积、混合精度反向、优化器与调度 | [task06](./tasks/task06_gradient_and_update/README.md) | 📝 待开始 |
| 07 | 重算、搬运与驻留策略 | 12/28 ~ 12/30 | 激活检查点、激活卸载、统一显存账本 | [task07](./tasks/task07_recompute_offload_memory/README.md) | 📝 待开始 |

## 二、预训练实战（训练营《大模型预训练》）

| 模块 | 核心内容 | 状态 |
| :--- | :--- | :---: |
| 分词器 | BPE 原理与手写实现、训练自己的分词器 | 📝 |
| 数据工程 | 清洗、去重、配比，`datatrove` 迷你数据管线 | 📝 |
| 训练配方 | CLM 目标、Scaling Laws、WSD 调度 | 📝 |
| 大作业 | 从零训练一个会写诗的迷你大模型 | 📝 |

---

## 三、目录结构

```text
LLM-Pretrain-And-Infra/
├── tasks/          # hugging-infra 7 项打卡（每项含笔记与实验代码）
├── pretrain/       # 训练营预训练实战（分词器、数据管线、迷你诗歌模型）
└── README.md       # 总导航
```

## 四、系列仓库

| 阶段 | 仓库 | 状态 |
| :--- | :--- | :---: |
| 1. 底层原理 | [Transformer](https://github.com/lizhuofan-curry/Transformer) | ✅ |
| 2. 架构与预训练 | **LLM-Pretrain-And-Infra**（本仓库） | 🔄 |
| 3. 后训练与推理 | LLM-PostTrain-And-vLLM | 📝 |
| 4. Agent 全栈 | AI-Agent-Engineering | 📝 |
