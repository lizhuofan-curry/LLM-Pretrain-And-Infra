# Task 2 · 前馈网络、专家容量与稀疏计算（SwiGLU / MoE）

> **返回导航**：[README.md](../../README.md) | **打卡 Issue**：[hugging-infra#345](https://github.com/datawhalechina/hugging-infra/issues/345) | **官方教程**：[07_mlp_ffn_evolution.md](https://github.com/datawhalechina/llm-algo-leetcode/blob/main/topic_discussion/llm_architecture_evolution/07_mlp_ffn_evolution.md) · [02_SwiGLU_Activation.ipynb](https://github.com/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/02_SwiGLU_Activation.ipynb) · [06_MoE_Router.ipynb](https://github.com/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/06_MoE_Router.ipynb) | **截止时间**：见 [根 README 打卡表](../../README.md#-一hugging-infra-架构与训练打卡)

---

## 1. 核心问题

每个词元经过哪些参数，门控前馈网络（SwiGLU）与混合专家（MoE）如何在不线性增加单步计算量的前提下扩展模型容量，以及如何理解路由、容量接纳与溢出边界？

> **进度说明**：当前已完成 **§4.1 最小打卡核心内容**（FFN 三代演进、`SwiGLUFFN`、`TopKRouter`、`build_capacity_plan` 与 `SparseMoEBlock`）；**§4.2**（负载均衡损失与容量深入）及 **§4.3**（专家并行与 All-to-All 通信基准）待后续回补。

---

## 2. `hugging-infra` 对应 Notebook

- `02_SwiGLU_Activation.ipynb`（已完成，复用 [`src/minillm/model/ffn.py`](../../src/minillm/model/ffn.py)）
- `06_MoE_Router.ipynb`（已完成，对应 [`src/minillm/model/moe.py`](../../src/minillm/model/moe.py)）
- `07_MoE_Load_Balancing_Loss.ipynb`（待学习）
- `80_MoE_Expert_Parallel_Benchmark.ipynb`（待学习）

---

## 3. 学习笔记（§4.1 最小打卡部分）

### 3.1 稀疏 MoE 路由与容量接纳数据流

```text
x [B, T, D]
  ├─► Router: Linear(D, E) + FP32 softmax ─► routing_probs [B, T, E] (留作均衡损失统计)
  │                                               │ topk(K) + 重归一化至和为 1
  │                                               ▼
  │                                     indices / weights [B, T, K]
  │                                               │
  │                                               ▼ 展平 N = B * T，capacity 门控 (溢出槽位置 False)
  └─► 按专家派发至已接纳的 SwiGLUFFN 专家 ──────► 加权累加 (+=) 写回 ─► output [B, T, D]
```

> 说明：`output` 为当前子层的 **增量更新**；外层 Decoder Block 再执行 `h_next = h + output`（`h` 为 Attention 残差后的主状态，进入 MoE 前先经 `RMSNorm`）。

### 3.2 FFN 三代演进与 SwiGLU 参数预算（Q1 ~ Q3）

| 演进阶段 | 核心路径 | 关键特征与取舍 |
| :--- | :--- | :--- |
| **普通两矩阵 FFN** | `up_proj(D → 4D) → ReLU/GELU → down_proj(4D → D)` | 逐词元内部做非线性特征重组；`GELU` 比 `ReLU` 平滑，缓解负半轴硬截断 |
| **门控三矩阵 SwiGLU** | `F.silu(gate) * up → down_proj` | 将内容生成与放行门控拆为两条分支；常用 `gate_up_proj` 融合投影减少算子调度 |
| **稀疏混合专家 MoE** | `Router → Top-K 选择 → 容量接纳 → 专家 FFN → 加权合并` | 解耦 **总参数容量** 与 **单词元激活计算量**；引入路由、容量溢出与跨卡通信约束 |

- **Attention 与 FFN 分工**（Q1）：Attention 负责跨词元上下文聚合，FFN 负责单个词元特征通道内的非线性重组；若缺少 FFN，模型整体会退化为缺少逐位置非线性映射的线性加权聚合。
- **先升维再降维**（Q2）：升维扩大中间特征组合空间，中间激活函数避免两次线性变换退化为一次线性映射，降回 `D` 才能与残差主干相加并堆叠多层。
- **SwiGLU 预算对齐**（Q3）：普通 FFN 含 `2` 个矩阵（默认 `4D` 时参数量为 $2 \cdot D \cdot 4D = 8D^2$），SwiGLU 含 `3` 个矩阵，为保持参数预算等价，中间维按 $H = \frac{8}{3} D$ 计算并向上对齐硬件倍数（例如 `4096 -> 11008`）。

### 3.3 稀疏激活、维度流转与容量接纳（Q4 & 核心难点梳理）

1. **总参数量与单次激活计算量的分离**
   - MoE 省的不是 **总参数量**（部署时全量常驻仍须按总权重估算显存，或结合量化、分片、卸载），而是每个词元实际参与计算的 **激活参数量**。
   - 专家从 `4` 个扩为 `8` 个而 `Top-2` 不变时，总专家参数容量翻倍，但单词元激活的专家数仍为 `2` 个。
   - **细粒度专家**：若保持总参数与激活量不变，将单专家中间维缩小 `s` 倍（如 `4096 -> 1024`），同时将专家总数 `E` 与 `Top-K` 同步放大 `s` 倍（`8` 选 `2` → `32` 选 `8`），总参数 `8P` 与激活量 `2P` 不变（仅 Router 输出投影略增），而组合空间大幅扩大，代价是调度与通信更细碎。
   - **共享专家 + 路由专家**：共享专家对所有词元必经（不走 `Top-K`），承接通用特征；路由专家承担差异化专长。

2. **展平 `N = B * T` 的对齐与还原**
   - 设 `B = 2, T = 3`，则第 `2` 句第 `1` 个词 `(b = 1, t = 0)` 对应第 `n = 1 * 3 + 0 = 3` 行，可用 `n // T` 与 `n % T` 无损还原。
   - 展平后，`flat_x`、`flat_experts`、`flat_weights` 三张表按同一行号严格对齐；FFN 对每一行独立计算，展平仅便于把不同句子里选中同一专家的词元一次性取出批算，不会混合词向量。但需注意：`capacity` 在整批共享，先后顺序会影响哪些槽位被接纳。

3. **区分 `D`、`K`、`E` 维度与 `torch.where` 槽位**
   - `routing_probs` 为 `[N, E]`（在 `FP32` 下计算完整 `softmax`，降低概率舍入误差，并留作后续负载均衡辅助损失统计）；
   - `flat_experts` 与 `flat_weights` 均为 `[N, K]`；
   - `torch.where((flat_experts == expert_idx) & accepted_mask)` 返回的是 `(token_idx, kth_slot)`，前者为词元行号，后者为该词元的 `Top-K` 槽位编号；
   - 每个 `SwiGLUFFN` 专家输入与输出均为 `[n_acc, D]`，`weights` 扩展为 `[n_acc, 1]` 后逐行相乘，并用 **`+=`** 将多路选中专家的输出增量累加回同一行（若写成 `=` 会覆盖先前专家结果）。

4. **Top-K 重归一化与容量溢出语义**
   - **为何重归一化**：截取 `Top-K` 后的概率和通常小于 `1`（例如 `[0.64, 0.24]` 之和为 `0.88`），直接加权会系统性压小输出尺度；在 `keepdim=True` 下除以本行之和（得到约 `[0.727, 0.273]`）可保持输出尺度稳定。该步骤发生在容量检查之前。
   - **容量门控与溢出**：受静态张量形状、显存预算与多卡木桶效应（长尾同步）约束，每个专家本轮最多接纳 `capacity` 个请求。超出部分记入 `overflow_per_expert = (expert_load - capacity).clamp_min(0)`。
   - **`overflow` 不等同于完全丢失专家的 token 数**：被拒的是 **分配槽位**。以 `[[0, 1], [0, 2], [0, 3], [0, 1]]`、`capacity = 2` 为例，需求为 `[4, 2, 1, 1]`，专家 `0` 接纳前两行 `(0, 0)`、`(1, 0)` 并拒掉 `(2, 0)`、`(3, 0)`，最终溢出为 `[2, 0, 0, 0]`，但第 `2`、`3` 行仍保留了各自的第二路专家。
   - **维度守恒与增量语义**：丢弃不会删除词元或减少张量维度。仅当某个词元的 `K` 路全被拒绝时，对应行在 `flat_output` 中保持全 `0`，经外层残差连接后等价于 `h + 0 = h` 原样直通。当前 `moe.py` 在仅拒掉一路时不对剩余权重二次重归一化，也不包含训练阶段的负载均衡辅助损失（Aux Loss）。

5. **离散选择与反向传播边界**
   - `capacity` 是传入的整型超参数，专家编号与 `accepted_mask` 为离散选择；反向传播沿参与计算的连续参数（`gate` 权重、重归一化权重与各已激活专家参数）回传梯度。
   - `overflow` 全为 `0` 仍可能出现严重负载偏斜；早期某专家因随机初始化占优引发的正反馈称为 **马太效应**（路由坍缩）。

---

## 4. 本仓手写源码对照与实测验证（CPU 离线）

| 模块 | 文件路径 | 核心职责与接口要点 |
| :--- | :--- | :--- |
| 前馈网络 | [`src/minillm/model/ffn.py`](../../src/minillm/model/ffn.py) | `SwiGLUFFN` 与 `calculate_intermediate_size`（`8/3` 对齐至 `256` 倍数） |
| 混合专家 | [`src/minillm/model/moe.py`](../../src/minillm/model/moe.py) | `TopKRouter`、`build_capacity_plan` 与 `SparseMoEBlock`（复用 `SwiGLUFFN` 作为路由专家） |

### 4.1 运行验证记录

- **运行环境**：MacBook Pro（Apple Silicon，`CPU`，`uv` 管理的 `.venv` 环境）。
- **复现命令**：`uv run python src/minillm/model/moe.py`
- **固定参数**：`B = 2, T = 6, D = 32, E = 4, K = 2, capacity = 4`（随机种子 `42`，`expert_intermediate_size = 64`）。
- **本人实测输出**：`✅ MoE 验证全部通过！expert_load=[6, 5, 7, 6], overflow=[2, 1, 3, 2]`
- **补充细粒度复测记录**（逐行核查 `accepted_mask`）：`24` 次分配请求（`2 × 6 × 2`）中共接纳 `16` 次、拒绝 `8` 次，其中完全未获任何专家接纳的是第 `8 ~ 11` 行共 `4` 个词元（从 `0` 编号），进一步印证 `overflow` 计数不等同于丢失 token 数。
- **结论边界**：形状、概率和、权重和、编号范围与请求总数各自检查不同约束（例如编号范围断言不证明唯一性，`x.grad` 有限仅证明当次输入梯度存在且有限，不能证明所有专家和 Router 梯度均非零）；本验证不包含负载均衡训练、多卡 All-to-All 通信与 GPU 峰值显存/延迟基准。

![MoE 运行验证截图](./assets/moe_router_verify.png)
