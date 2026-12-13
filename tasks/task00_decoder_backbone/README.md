# Task 0 · 解码器主干与训练起点

- **打卡 Issue**：[hugging-infra#343](https://github.com/datawhalechina/hugging-infra/issues/343)
- **截止时间**：`2026-12-14 12:00`
- **状态**：📝 进行中

## 核心问题
输入怎样经过 Decoder-only 模型形成预测，并与目标构成交叉熵损失？

## 最小打卡要点
1. **Q1**：Token、Decoder-only、自回归生成、Next-Token Prediction
2. **Q2**：因果掩码（Causal Mask）、防止信息泄漏、训练与推理一致性
3. **Q3**：Attention（Token 间信息交互）与 FFN（特征非线性变换）的分工
4. **Q4**：残差连接（梯度恒等直通）与 RMSNorm / LayerNorm（稳定激活与梯度尺度）
