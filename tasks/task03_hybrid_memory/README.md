# Task 3 · SSM 与混合记忆

> **返回导航**：[README.md](../../README.md) | **打卡 Issue**：[hugging-infra#346](https://github.com/datawhalechina/hugging-infra/issues/346) | **截止时间**：见 [根 README 打卡表](../../README.md#-一hugging-infra-架构与训练打卡)

## 1. 本关要回答的问题

当历史信息被压缩进固定形状的递推状态后，模型保留与检索信息的方式如何变化？显式 KV 历史、线性注意力与状态空间模型（SSM）以及 Attention-SSM 混合架构各自承担什么记忆职责，又有哪些不可忽视的边界？

## 2. `hugging-infra` 对应材料与当前完成范围

- **§4.1 最小打卡（已完成）**：
  - [10_linear_attention_ssm_and_hybrid.md](https://github.com/datawhalechina/llm-algo-leetcode/blob/main/topic_discussion/llm_architecture_evolution/10_linear_attention_ssm_and_hybrid.md)
  - [45_Linear_Attention_and_Recurrent_State.ipynb](https://github.com/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/45_Linear_Attention_and_Recurrent_State.ipynb)
  - 核心实现：[src/minillm/model/linear_attention.py](../../src/minillm/model/linear_attention.py)（提交 `4965310`）
- **§4.2 / §4.3 扩展与 GPU 基准（待回补）**：
  - `ARCH-HYBRID-MEMORY_Attention_SSM_Hybrid.ipynb`
  - `77_Long_Sequence_Memory_Architecture_Benchmark.ipynb`

## 3. 学习笔记

### 3.1 三种历史记忆接口对比

| 记忆接口 | 保存内容 | 当前词元利用历史的方式 | 推理状态随长度 `T` 的变化 | 主要优势与代价 |
| :--- | :--- | :--- | :--- | :--- |
| 显式 KV 历史（标准注意力） | 每个历史词元的 `K`、`V` | 查询向量对历史 `K/V` 做内容相关检索（含 Softmax 归一化） | 线性增长 | 任意位置精确检索直观；长上下文缓存与访存压力大 |
| 局部 / 稀疏访问 | 部分窗口或选中的历史块 | 仅读取窗口内或被选中的历史位置 | 受窗口或预算约束 | 降低访问范围；可能遗漏窗口外关键信息 |
| 线性注意力 / SSM 状态 | 固定形状的累积统计或选择性状态 | 递推更新状态并从中读取当前输出 | **形状固定** | 长序列推理状态不线性膨胀；难以还原任意单个历史词元 |

### 3.2 线性注意力的递推形式与维度流转（PyTorch 行向量约定）

在线性注意力中，使用正特征映射 $\phi(x) = \text{ReLU}(x) + 1$ 替代 Softmax，确保映射结果严格为正（避免归一化分母为零）。由于移除了不可分解的 Softmax 指数项，可利用矩阵乘法结合律将与历史位置 `i` 无关的 $\phi(q_t)$ 提取到求和号外侧。

设批次大小为 `B`，序列长度为 `T`，键/查询特征维为 `D`，值特征维为 `D_v`。在第 `t` 步，输入行向量为 $q_t, k_t \in \mathbb{R}^{1 \times D}$ 与 $v_t \in \mathbb{R}^{1 \times D_v}$（代码保留批次维 `B`）：

1. **分子状态更新**（包含 $v_t$，对应加权总和的累积矩阵）：

$$S_t = S_{t-1} + \phi(k_t)^T v_t$$

2. **分母状态更新**（不含 $v_t$，对应归一化权重总和的累积特征）：

$$z_t = z_{t-1} + \phi(k_t)$$

3. **当前步归一化输出读取**：

$$y_t = \frac{\phi(q_t) S_t}{\phi(q_t) z_t^T}$$

| 张量 | 形状 | 语义说明 | 是否随 `T` 增长 |
| :--- | :--- | :--- | :---: |
| `q_t` / `k_t` | `[B, 1, D]` | 当前时间步的查询与键（经 $\phi$ 映射后严格大于 0） | 否 |
| `v_t` | `[B, 1, D_v]` | 当前时间步的值向量（不经过 $\phi$） | 否 |
| `state`（$S_t$） | `[B, D, D_v]` | 累积 $\phi(k_i)^T v_i$ 的联合状态矩阵 | **否** |
| `normalizer`（$z_t$） | `[B, 1, D]` | 累积 $\phi(k_i)$ 的归一化辅助状态 | **否** |
| `numerator` | `[B, 1, D_v]` | $\phi(q_t) S_t$，当前步加权总和 | 否 |
| `denominator` | `[B, 1, 1]` | $\phi(q_t) z_t^T$，当前步权重总和（正标量） | 否 |
| `out_t`（$y_t$） | `[B, 1, D_v]` | 归一化输出向量 | 否 |

> **写法说明**：数学教材常用列向量约定写作 $S_t = S_{t-1} + \phi(k_t) v_t^T$ 与 $y_t = \frac{\phi(q_t)^T S_t}{\phi(q_t)^T z_t}$；本仓库代码统一采用 PyTorch 行向量约定，两种写法对应的矩阵形状与计算结果完全等价。

### 3.3 线性注意力、SSM（Mamba）与混合架构

- **线性注意力 vs SSM**：两者在推理时均维护固定形状状态，但参数化与状态来源不同。基础线性注意力保留 `Q/K/V` 分工并累加 $\phi(k_t)^T v_t$（经典形式无输入控制的遗忘门）；SSM 则通过状态转移与输入注入直接演化内部状态：

$$s_t = A_t s_{t-1} + B_t x_t, \qquad y_t = C_t s_t$$

  Mamba 引入的选择性机制使控制量随当前输入动态变化，从而按输入重要性决定保留旧状态或注入新信息。
- **固定状态的边界**：固定的是单层、单序列在 **推理阶段的状态形状**，并不代表训练反向传播的峰值显存与序列长度无关；若反向传播保存各步中间状态，仍会产生长度相关存储。
- **现代混合架构演进**：实际大模型通常不在单一记忆机制上做全有或全无的选择，而是按层分工——以多数 SSM / 线性注意力层（如 Mamba-2、Gated DeltaNet、Lightning Attention）低成本推进上下文，配合少量全注意力层（如 `7:1` 或 `3:1` 等比例）保留精确的全局内容检索，并常与稀疏 MoE 结合以扩大总参数容量同时控制单 token 激活计算量。代表性模型包括 Jamba、MiniMax-01、Qwen3-Next / Qwen3.5、Nemotron-H、Zamba2 与 Granite 4.0。

### 3.4 关键 Q&A（易混淆点澄清）

1. **为什么简单累加 $s_t = s_{t-1} + x_t$ 不够用？**
   输入序列 `[1, 2]` 与 `[2, 1]` 都会得到相同的状态 `3`，顺序信息不可恢复。状态压缩能否保留所需关系取决于更新规则与状态容量（例如引入衰减系数后，两个序列会落到不同状态）。
2. **`z_t` 里只有 $\phi(k_i)$，它本身就是权重吗？**
   不是。注意力权重始终由查询与键共同决定，即 $\phi(q_t)\phi(k_i)^T$。`z_t` 只是提前累加了与历史位置 `i` 相关的 $\phi(k_i)$；直到当前 $\phi(q_t)$ 到来并执行 $\phi(q_t) z_t^T$ 后，才得到完整的权重总和。
3. **为什么必须除以分母 $\phi(q_t) z_t^T$？**
   若不归一化，随着序列长度增长，累加项规模会不断放大导致数值漂移；除以权重总和后得到加权平均，并配合严格为正的 $\phi(x)$ 防止除零。

### 3.5 本仓库源码对照

- [src/minillm/model/linear_attention.py](../../src/minillm/model/linear_attention.py)：
  - `positive_feature_map(x)`：实现 `F.relu(x) + 1.0` 并拒绝空张量；
  - `LinearAttention.forward(queries, keys, values)`：按时间步递推更新 `state`（`[B, D, D_v]`）与 `normalizer`（`[B, 1, D]`），执行 `numerator / denominator` 归一化输出，最终沿时间维 `dim=1` 拼接得到 `[B, T, D_v]`；
  - `__main__` 自测覆盖：固定状态字节不变（`T=6` vs `T=60`）、前缀因果性（修改最后一个 token 的 `K/V` 不影响前 `T-1` 个输出）以及非法维度拦截。

## 4. 实验记录

### 4.1 CPU 最小机制验证（非真实大模型吞吐基准）

- **代码版本**：`4965310`（`src/minillm/model/linear_attention.py`）
- **设备与精度**：MacBook Pro CPU，`float32`
- **固定参数**：`B = 2, D = 8, D_v = 4`；变化变量：序列长度 `T = 6` vs `T = 60`
- **复现命令**：

```bash
/Users/zhuo/Agent相关/LLM-Pretrain-And-Infra/.venv/bin/python /Users/zhuo/Agent相关/LLM-Pretrain-And-Infra/src/minillm/model/linear_attention.py
```

- **实测输出**：
  - `✅ 线性注意力递推状态验证通过！T=6 状态字节=320, T=60 状态字节=320（完全不变）`
  - 字节核验：`state` 含 `2 × 8 × 4 = 64` 个元素，`normalizer` 含 `2 × 1 × 8 = 16` 个元素，合计 `80 × 4 = 320` 字节，与 `T` 无关。
  - 因果性核验：将 `B = 1, T = 4` 样例中最后一个 token 的 `K` 和 `V` 各加 `100.0` 后，前 `3` 个位置输出在 `atol = 1e-6` 内保持不变。
- **结论边界**：本实验仅验证单层递推状态形状固定性、前缀因果性与输入契约，不包含真实 CUDA 吞吐、延迟或任务质量结论；GPU 基准与混合层实验留待 §4.2 / §4.3 回补。

![linear_attention_verify](./assets/linear_attention_verify.jpg)
