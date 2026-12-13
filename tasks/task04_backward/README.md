# Task 4 · Transformer 局部反向与保存状态

> **返回导航**：[README.md](../../README.md) | **打卡 Issue**：[hugging-infra#347](https://github.com/datawhalechina/hugging-infra/issues/347) | **截止时间**：见 [根 README 打卡表](../../README.md#-一hugging-infra-架构与训练打卡)

## 1. 本关要回答的问题

Transformer 前向传播中哪些中间张量必须被 Autograd 保存用于反向求导，Attention、归一化与交叉熵的局部梯度是怎样回传的？

## 2. `hugging-infra` 对应 Notebook

- `07_PyTorch_Autograd_and_Backward.ipynb`
- `09_Activation_and_Loss_Backward.ipynb`
- `10_Attention_Backward_and_Custom_Autograd.ipynb`

## 3. 学习笔记

（待补充：直觉类比 → 公式与维度流转 → 代码实验 → 核心 Q&A）

## 4. 实验记录

（待补充）
