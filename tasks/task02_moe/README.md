# Task 2 · 前馈网络、专家容量与稀疏计算（SwiGLU / MoE）

> **返回导航**：[README.md](../../README.md) | **打卡 Issue**：[hugging-infra#345](https://github.com/datawhalechina/hugging-infra/issues/345) | **截止时间**：见 [根 README 打卡表](../../README.md#-一hugging-infra-架构与训练打卡)

## 1. 本关要回答的问题

门控前馈网络（SwiGLU）与混合专家（MoE）如何在不线性增加单步计算量的前提下扩展模型容量，以及如何防止专家路由坍缩？

## 2. `hugging-infra` 对应 Notebook

- `02_SwiGLU_Activation.ipynb`
- `06_MoE_Router.ipynb`
- `07_MoE_Load_Balancing_Loss.ipynb`

## 3. 学习笔记

（待补充：直觉类比 → 公式与维度流转 → 代码实验 → 核心 Q&A）

## 4. 实验记录

（待补充：注意按接口约定将 MoE 负载均衡辅助损失与主交叉熵损失单列记录）
