# 第八章大作业：从零训练一个会写诗的迷你大模型（`poetry-llm`）

## 端到端 6 步流水线
1. `prepare_data.py`：清洗 `chinese-poetry/全唐诗` 语料（10~200 字、去重、可选简繁转换）输出 `data/corpus.txt`
2. `train_tokenizer.py`：训练 `vocab_size = 8000` 的 BPE 分词器
3. `pack_data.py`：拼接 `<|endoftext|>` 并打包为 `uint16` 的 `data/train_ids.npy`
4. `model.py`：复用 `pretrain/03_modern_arch` 中的现代 `MiniLLM` 架构
5. `train.py`：AdamW + WSD 调度 + 梯度裁剪 + 定期 eval loss/PPL 与完整 checkpoint 保存
6. `generate.py`：支持 `temperature` 与 `top_k` 采样生成五言/七言古诗

## 三档算力配置
| 档位 | 参数量 | 核心配置 | 适用硬件 |
| :--- | :---: | :--- | :--- |
| **入门档** | `~5M` | `dim=256, n_layers=4, n_heads=4, n_kv_heads=2, ffn=768` | MacBook Pro / CPU |
| **标准档** | `~28M` | `dim=512, n_layers=8, n_heads=8, n_kv_heads=2, ffn=1536` | 拯救者 RTX 5060 / 4090 |
| **进阶档** | `~80M` | `dim=768, n_layers=12, n_heads=12, n_kv_heads=4, ffn=2048` | 云端高显存 GPU |
