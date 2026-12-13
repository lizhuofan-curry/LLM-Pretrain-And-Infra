# 《大模型预训练》1~7 章工程实战

本目录对应《大模型预训练》课程 1~7 章的分模块代码实现与笔记沉淀（第 8 章端到端大作业见 [../poetry-llm/](../poetry-llm/README.md)）：

| 模块目录 | 对应章节 | 核心内容与实操 | 状态 |
| :--- | :--- | :--- | :---: |
| [01_tokenizer](./01_tokenizer/README.md) | 第 2 章 分词器 | 手写 `SimpleBPE`、`tokenizers` 训练中文+代码 BBPE、Fertility 对比 | 📝 待开始 |
| [02_data_pipeline](./02_data_pipeline/README.md) | 第 3 章 数据工程 | 启发式过滤、`datatrove` 清洗、MinHash+LSH 去重、文档内掩码与防污染 | 📝 待开始 |
| [03_modern_arch](./03_modern_arch/README.md) | 第 4 章 现代架构 | RMSNorm、RoPE/YaRN、SwiGLU、GQA/MLA、MoE 路由与 `MiniLLM` 组装 | 📝 待开始 |
| [04_training_stability](./04_training_stability/README.md) | 第 5~6 章 配方与稳定 | Scaling Laws、WSD 调度与退火、QK-Norm、bf16、Loss Spike 排查与续训 | 📝 待开始 |
| [05_distributed_infra](./05_distributed_infra/README.md) | 第 7 章 分布式训练 | 显存 16B/param 账本、DDP、ZeRO/FSDP、TP/PP、MoE 专家并行 EP 与 FP8 | 📝 待开始 |
