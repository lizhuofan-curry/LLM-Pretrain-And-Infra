# Task 0 · 解码器主干与训练起点

> **返回导航**：[README.md](../../README.md) | **打卡 Issue**：[hugging-infra#343](https://github.com/datawhalechina/hugging-infra/issues/343) | **截止时间**：见 [根 README 打卡表](../../README.md#-一hugging-infra-架构与训练打卡)

## 1. 本关要回答的问题

输入怎样经过 Decoder-only 模型形成预测，并与目标构成交叉熵损失？

## 2. 最小打卡要点

1. **Q1**：Token、Decoder-only、自回归生成与 Next-Token Prediction
2. **Q2**：因果掩码（Causal Mask）、防止未来信息泄漏与训练/推理一致性
3. **Q3**：Attention（Token 间信息交互）与 FFN（逐位置非线性变换）的分工
4. **Q4**：残差连接（梯度恒等直通）与 RMSNorm / LayerNorm（稳定激活与梯度尺度）

## 3. 最小工程验证要点

- 基于 `src/minillm/` 跑通最小 Decoder-only 前向、单次标签移位（`T + 1` → `input_ids` / `labels`）、因果掩码与交叉熵损失；
- 在 CPU 上完成一次反向传播与参数更新，核对张量维度 `[B, T]` → `[B, T, V]` 及全 `PAD` 边界无 `NaN`。

## 4. 学习笔记与实验记录

（待补充）
