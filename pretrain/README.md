# 《大模型预训练》1~7 章工程实战

> **返回导航**：[README.md](../README.md) | **核心接口约定**：[五项接口契约](../README.md#-三核心接口约定与依赖方向)

本目录对应《大模型预训练》课程 1~7 章的章节索引、学习笔记与分模块实验记录（第 8 章端到端大作业见 [../poetry-llm/](../poetry-llm/README.md)）。

## 第 1 章：环境与工程入口

- **环境管理**：根目录使用 [pyproject.toml](../pyproject.toml) 与 `uv` 统一管理 Python 依赖，安装可编辑包 `minillm`（执行 `uv sync` 与 `uv run pytest`）；
- **统一代码底座**：所有可复用的模型、数据与训练组件统一沉淀在 [../src/minillm/](../src/minillm/__init__.py)，本目录下各章节文件夹仅放笔记、推导与课程脚本，不参与跨模块 Python 导入；
- **接口约束**：在编写任何训练或评估脚本前，统一遵守根 README 中的五项核心接口约定（标签单次移位、布尔掩码 `True` 允许、输出未归一化 `logits`、按整次更新有效目标数归一、推理导出与续训包分离）。

## 章节导航

| 模块目录 | 对应章节 | 核心内容与实操 | 状态 |
| :--- | :--- | :--- | :---: |
| [pyproject.toml](../pyproject.toml) · [src/minillm](../src/minillm/__init__.py) | 第 1 章 环境与工程规范 | `uv` 工程初始化、可安装包布局、五项接口约定与离线 CPU 测试入口 | 🔄 进行中 |
| [01_tokenizer](./01_tokenizer/README.md) | 第 2 章 分词器 | 手写 `SimpleBPE`、`tokenizers` 训练中文+代码 BBPE、Fertility 对比 | 📝 待开始 |
| [02_data_pipeline](./02_data_pipeline/README.md) | 第 3 章 数据工程 | 启发式过滤、`datatrove` 清洗、MinHash+LSH 去重、文档内掩码与防污染 | 📝 待开始 |
| [03_modern_arch](./03_modern_arch/README.md) | 第 4 章 现代架构 | RMSNorm、RoPE/YaRN、SwiGLU、GQA/MLA、MoE 路由与 `MiniLLM` 组装 | 📝 待开始 |
| [04_training_stability](./04_training_stability/README.md) | 第 5~6 章 配方与稳定 | Scaling Laws、WSD 调度与退火、QK-Norm、`bf16`、Loss Spike 排查与续训 | 📝 待开始 |
| [05_distributed_infra](./05_distributed_infra/README.md) | 第 7 章 分布式训练 | 显存 `16B/param` 账本、DDP、ZeRO/FSDP、TP/PP、MoE 专家并行 EP 与 FP8 | 📝 待开始 |
