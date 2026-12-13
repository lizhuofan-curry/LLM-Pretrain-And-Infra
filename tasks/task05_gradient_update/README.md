# Task 5 · 计算图、梯度与有效更新

> **返回导航**：[README.md](../../README.md) | **打卡 Issue**：[hugging-infra#348](https://github.com/datawhalechina/hugging-infra/issues/348) | **截止时间**：见 [根 README 打卡表](../../README.md#-一hugging-infra-架构与训练打卡)

## 1. 本关要回答的问题

在梯度累积、混合精度（AMP / `bf16`）与学习率调度并存时，如何保证多次微批次累积得到的梯度更新与整批训练数学等价？

## 2. `hugging-infra` 对应 Notebook

- `11_Gradient_Accumulation.ipynb`
- `TRAIN-MIXED-PRECISION-BACKWARD_Mixed_Precision_Backward.ipynb`
- `12_Optimizer_Updates_and_Learning_Rate_Scheduling.ipynb`

## 3. 关键对照要点

- **不均衡有效词元对照（`2 + 6` 示例）**：当同一次更新包含两个微批次且有效目标词元数分别为 `2` 与 `6` 时，简单按微批次均值再平均会产生权重偏差；必须按整次更新的有效目标词元总数（`8`）归一，才能与整批训练的梯度严格一致。

## 4. 学习笔记与实验记录

（待补充）
