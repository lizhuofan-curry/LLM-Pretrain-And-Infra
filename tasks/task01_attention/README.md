# Task 1 · 注意力表示、位置与访问范围

> **返回导航**：[README.md](../../README.md) | **打卡 Issue**：[hugging-infra#344](https://github.com/datawhalechina/hugging-infra/issues/344) | **截止时间**：见 [根 README 打卡表](../../README.md#-一hugging-infra-架构与训练打卡)

## 1. 本关要回答的问题

现代大模型如何在长上下文与推理吞吐约束下，同时压缩 KV Cache 表示并扩展位置与注意力访问范围？

本关包含两个紧密衔接的主题：

- **主题 A · KV 表示与压缩（MHA / GQA / MLA）**：固定头维、序列长度、批量与精度，对照 MHA、GQA、MLA 的 KV Cache 字节开销、峰值显存与前向延迟；
- **主题 B · 位置编码与访问范围（RoPE / 滑动窗口 / 稀疏访问）**：理解 RoPE 相对位置旋转及长上下文外推，对比全因果、局部滑动窗口与稀疏访问模式的计算和显存特性。

## 2. `hugging-infra` 对应 Notebook

### 主题 A：KV 表示与压缩

- `04_Attention_MHA_GQA.ipynb`
- `ARCH-MLA_Multihead_Latent_Attention.ipynb`
- `71_MLA_KV_Cache_Architecture_Benchmark.ipynb`

### 主题 B：位置编码与访问范围

- `03_RoPE_Tutorial.ipynb`
- `44_Local_Sliding_and_Sparse_Attention.ipynb`
- `78_Attention_Access_Pattern_Benchmark.ipynb`

## 3. 学习笔记

（待补充：直觉类比 → 公式与维度流转 → 代码实验 → 核心 Q&A）

## 4. 实验记录

（待补充：统一引用 `experiments/` 下的 MHA / GQA / MLA 与访问范围对照实验）
