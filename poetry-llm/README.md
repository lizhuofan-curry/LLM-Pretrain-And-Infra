# 第八章大作业：从零训练一个会写诗的迷你大模型（`poetry-llm`）

> **返回导航**：[README.md](../README.md) | **核心包底座**：[src/minillm](../src/minillm/__init__.py)

## 数据隔离与工程原则

- **防泄漏切分**：按 **整诗与重复组** 隔离划分 `train / val / test`，禁止将同一首诗或近似重复变体拆入不同集合；
- **分词器边界**：BPE 分词器 **仅在训练集上拟合**，禁止使用验证集或测试集统计词频；
- **独立打包**：`train`、`val`、`test` 分别独立拼接 `<|endoftext|>` 并打包，互不跨集合拼块；
- **单向依赖**：训练与推理脚本 **单向依赖** `src/minillm` 中的模型与训练组件，不从 `pretrain/` 章节目录导入代码。

## 端到端 6 步流水线

1. `prepare_data.py`：清洗 `chinese-poetry/全唐诗` 语料（长度过滤、近似重复分组、可选简繁统一），按整诗与重复组隔离输出 `train / val / test` 文本；
2. `train_tokenizer.py`：仅在 `train` 语料上拟合 `vocab_size = 8000` 的 BPE 分词器；
3. `pack_data.py`：分别对 `train / val / test` 拼接 `<|endoftext|>` 并打包为 `uint16` 数组（如 `data/train_ids.npy`、`data/val_ids.npy`）；
4. `model.py`：单向调用 `src/minillm` 中的现代 `MiniLLM` 架构与配置接口；
5. `train.py`：AdamW + WSD 调度 + 梯度裁剪 + 定期 `val` loss/PPL 评估，并分离保存推理导出权重与可恢复训练包；
6. `generate.py`：支持 `temperature` 与 `top_k` / `top_p` 采样生成五言/七言古诗。

## 候选算力配置（以实测显存与耗时为准）

> 下表为启动前的候选档位参考，实际批次大小、序列长度与训练步数以本地 MacBook Pro CPU 及远程 RTX 5060 / 4090 实测显存与吞吐为准。

| 档位 | 参考参数量 | 候选配置 | 目标硬件 |
| :--- | :---: | :--- | :--- |
| **入门档** | `~5M` | `dim=256, n_layers=4, n_heads=4, n_kv_heads=2, ffn=768` | MacBook Pro CPU 小样本验证 |
| **标准档** | `~28M` | `dim=512, n_layers=8, n_heads=8, n_kv_heads=2, ffn=1536` | 拯救者 RTX 5060 / AutoDL RTX 4090 |
| **进阶档** | `~80M` | `dim=768, n_layers=12, n_heads=12, n_kv_heads=4, ffn=2048` | 云端高显存 GPU（按需） |
