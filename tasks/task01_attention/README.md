# Task 1 · 注意力表示、位置与访问范围

> **返回导航**：[README.md](../../README.md) | **打卡 Issue**：[hugging-infra#344](https://github.com/datawhalechina/hugging-infra/issues/344) | **官方教程**：[04_attention_evolution.md](https://github.com/datawhalechina/llm-algo-leetcode/blob/main/topic_discussion/llm_architecture_evolution/04_attention_evolution.md) · [05_rope_position_encoding.md](https://github.com/datawhalechina/llm-algo-leetcode/blob/main/topic_discussion/llm_architecture_evolution/05_rope_position_encoding.md) | **截止时间**：见 [根 README 打卡表](../../README.md#-一hugging-infra-架构与训练打卡)

---

## 1. 核心问题

现代大模型如何在长上下文与推理吞吐约束下，同时压缩 KV Cache 表示并扩展位置与注意力访问范围？

本关包含两个紧密衔接的主题：

- **主题 A · KV 表示与压缩**（MHA / GQA / MLA）：固定头维、序列长度、批量、算子与精度，对照 MHA、GQA、MLA 的 KV Cache 字节开销、峰值显存与前向延迟；
- **主题 B · 位置编码与访问范围**（RoPE / 滑动窗口 / 稀疏访问）：理解 RoPE 相对位置旋转及长上下文外推，对比全因果、局部滑动窗口与稀疏访问模式的计算和显存特性。

> **进度说明**：当前已完成 **§4.1 最小打卡**（MHA / GQA / MQA、KV Cache、布尔掩码全遮蔽保护与 RoPE 复数旋转）、**§4.2 潜在注意力 MLA**（字节账本与单头内容分支重建 vs 矩阵吸收等价验证）及 **§4.3 局部滑动窗口与稀疏注意力**（滑窗与规则块稀疏掩码、连接账本、传播层数与窗口外零泄露验证），Task 1 全部核心任务已完成。

---

## 2. `hugging-infra` 对应 Notebook

### 主题 A：KV 表示与压缩

- `04_Attention_MHA_GQA.ipynb`（已完成）
- `ARCH-MLA_Multihead_Latent_Attention.ipynb`（已完成）
- `71_MLA_KV_Cache_Architecture_Benchmark.ipynb`（后续 GPU 基准选修）

### 主题 B：位置编码与访问范围

- `03_RoPE_Tutorial.ipynb`（已完成）
- `44_Local_Sliding_and_Sparse_Attention.ipynb`（已完成）
- `78_Attention_Access_Pattern_Benchmark.ipynb`（后续 GPU 基准选修）

---

## 3. 学习笔记

### 3.1 数据流总览与维度流转

```text
x [B, S_q, D_model]
  ├─ W_q ─► Q [B, H,    S_q, D] ─► (可选 RoPE 旋转 Q) ──┐
  ├─ W_k ─► K [B, H_kv, S_q, D] ─► (可选 RoPE 旋转 K) ──┼─► 沿 S 维拼接历史缓存 C_{t-1}
  │                                                      │        │
  │                                                      │        ▼ (存档未扩展的 H_kv 缓存 C_t)
  │                                                      │   repeat_kv: [B, H_kv, S_k, D] ─► [B, H, S_k, D]
  │                                                      │        │
  │                                                      │        ▼
  │                                                      │   scores = QK^T / sqrt(D) [B, H, S_q, S_k]
  │                                                      │        │ 掩码 (布尔下三角 True 允许 / 加性上三角 -inf)
  │                                                      │        ▼
  │                                                      │   probs = softmax(scores, dim=-1) [B, H, S_q, S_k]
  │                                                      │        │
  └─ W_v ─► V [B, H_kv, S_q, D] ─────────────────────────────────┴─► probs @ V [B, H, S_q, D]
                                                                       │ transpose + reshape + W_o
                                                                       ▼
                                                                  output [B, S_q, D_model]
```

### 3.2 `Q`、`K`、`V` 分工与缩放点积注意力（Q1 & Q4）

- **三向量分工**：`Q`（Query）表达当前位置的检索需求，`K`（Key）提供可见位置的检索特征，`V`（Value）承载待聚合的语义内容。注意力权重仅决定“分配比例”，语义聚合必须通过 `probs @ V` 完成。
- **缩放因子** `sqrt(D)`：当 `Q`、`K` 分量近似独立同分布（均值 `0`、方差 `1`）时，点积包含 `D` 项求和，方差线性放大至 `D`。除以 $\sqrt{D}$ 可将点积方差拉回 `1` 量级，防止大值将 `softmax` 推入饱和区而导致梯度趋近于 `0`。
- **因果掩码与两种口径**：
  - 加性掩码：可见位置填 `0`，不可见位置填 `-inf`（计算公式为 `scores + M`）。
  - 布尔掩码（本仓 `src/minillm` 统一契约）：下三角及对角线为 `True`（允许访问），上三角为 `False`（屏蔽），通过 `scores.masked_fill(~mask, float('-inf'))` 转换。
  - **为什么屏蔽位不能填 `0`**：若填 `0`，`softmax` 的 **分子** 为 $e^0 = 1$（而非归一化后的权重本身等于 `1`），仍会分摊概率权重并造成信息泄漏；填 `-inf` 后 $e^{-\infty} = 0$，对应权重才严格归零。
  - **全遮蔽行防 `NaN` 保护**：当某一行全部为 `False`（例如全 `PAD` 样本）时，直接执行 `softmax(-inf)` 会产生 `NaN`。工程实现需先标记 `all_masked = ~expanded_mask.any(dim=-1, keepdim=True)`，将该行 `scores` 临时置为 `0.0` 完成 `softmax` 后，再将对应输出权重严格归零，保证前向与反向均无 `NaN`。

### 3.3 多头注意力与 KV 头共享：MHA / GQA / MQA（Q2 & KV 账本）

- **多头注意力**（MHA）：将隐藏维度 `D_model` 拆分为 `H` 个并行子空间（`D = D_model / H`），各头独立计算缩放点积注意力后沿特征维拼接并经 `W_o` 完成跨头线性融合，避免单一权重分布被迫折中多种句法与语义关系。
- **KV 头共享对比**：三种方案均保持 `Q` 头数为 `H` 不变，仅改变实际存储的 `KV` 头数 `H_kv`（要求 `H` 能被 `H_kv` 整除）：

| 结构 | `H_kv` 与 `H` 的关系 | 缓存张量形状 | 单层单请求 KV 理论字节 | 主要权衡 |
| :--- | :---: | :--- | :--- | :--- |
| **MHA** | `H_kv = H` | `[B, H, S_k, D]` | $2 \cdot S \cdot H \cdot D \cdot b$ | 表达基线清晰，显存与访存随头数线性增长 |
| **GQA** | `1 < H_kv < H` | `[B, H_kv, S_k, D]` | $2 \cdot S \cdot H_{\text{kv}} \cdot D \cdot b$ | 在缓存开销与任务质量之间取得折中 |
| **MQA** | `H_kv = 1` | `[B, 1, S_k, D]` | $2 \cdot S \cdot D \cdot b$ | 压缩最激进，需验证质量退化幅度 |

> 以单层、单请求、`S = 1024`、`D = 64`、`b = 2`（`FP16` / `BF16`）为例，理论逻辑缓存分别为：`H_kv = 8` 时 `2 MiB`，`H_kv = 2` 时 `0.5 MiB`，`H_kv = 1` 时 `0.25 MiB`。该数值仅为构造账本，不包含显存对齐、元数据与分配器预留开销。

- **两个独立变量不可混淆**：`MQA / GQA / MLA` 改变的是每个历史词元的 **KV 表示与存储形式**，它们仍工作在相同的因果可见范围内；“能访问哪些词元”属于局部、滑动窗口或稀疏注意力问题，对比实验时必须固定其中一项再观察另一项。
- **公平基准控制变量**：对比不同注意力结构时，须固定层数、隐藏维度、头维、`B / S_prefill / S_decode`、数据类型、硬件与 **同一套执行算子**（例如统一走手写 `matmul` 或统一走 `F.scaled_dot_product_attention`），并同时约束任务质量底线，避免精度或算子差异淹没结构本身的影响。

### 3.4 Prefill / Decode 与训练、推理状态生命周期

| 阶段 / 场景 | 序列长度口径 | 留存的主要状态 | 生命周期与优化方向 |
| :--- | :--- | :--- | :--- |
| **训练前向** | 整句并行 `S_q = S_k`（配合因果掩码） | `Q / K / V`、分数、`Softmax` 等中间激活值 | 仅服务于当步 `backward()`，更新后释放；优化手段为重算与卸载（见 Task 6） |
| **推理 Prefill** | 一次性并行处理提示词 `S_q = S_k` | 预先计算并填入初始 `KV Cache` | 产出首词元前的准备阶段，计算密度高 |
| **推理 Decode** | 单步逐词生成 `S_q = 1, S_k = S_cached + 1` | 沿序列维持续追加未扩展 `H_kv` 的 `KV Cache` | 随请求持续增长直至生成结束；优化手段为 GQA、MLA、量化与 PagedAttention |

- **缓存存档时机**：`new_kv_cache = (xk, xv)` 必须在 `repeat_kv` 扩展 **之前** 执行；仅在当前注意力计算瞬间临时扩展 `KV` 头数以对齐 `Q` 头数，才能真正保留 GQA / MQA 的显存优势。

### 3.5 旋转位置编码（RoPE）（Q3）

- **设计目标**：区别于输入端直接相加的绝对位置编码，RoPE 仅对注意力中的 `Q` 和 `K` 按特征维度配对做二维旋转（不修改词嵌入，也不作用于 `V`），使位置 `m` 的查询与位置 `n` 的键做内积时仅依赖相对位置 `m - n`。
- **二维旋转矩阵与正交抵消证明**：

$$
R(m\theta) = \begin{pmatrix} \cos(m\theta) & -\sin(m\theta) \\ \sin(m\theta) & \cos(m\theta) \end{pmatrix}
$$

由于旋转矩阵满足正交性 $R(m\theta)^T = R(-m\theta)$ 且 $R(\alpha)R(\beta) = R(\alpha + \beta)$，位置 `m` 的 `q` 与位置 `n` 的 `k` 经旋转后的内积为：

$$
\bigl(R(m\theta)\, q\bigr)^T \bigl(R(n\theta)\, k\bigr) = q^T R(-m\theta)\, R(n\theta)\, k = q^T R\bigl((n - m)\theta\bigr)\, k
$$

绝对位置被自动消去，且旋转不改变向量模长。等价复数形式为乘以单位复数 $e^{im\theta} = \cos(m\theta) + i\sin(m\theta)$。

- **多尺度频率设计**：将偶数维度 `D` 划分为 `D / 2` 个二维平面（实现上可采用相邻配对或前半/后半配对，只要 `Q` 与 `K` 规则一致），各平面频率为：

$$
\theta_i = \text{base}^{-2i / D}, \quad i = 0, 1, \dots, \frac{D}{2} - 1
$$

低下标 `i` 对应高频（转得快，分辨率高，敏感于近距离关系），高下标 `i` 对应低频（转得慢，不易周期撞车，适合长距离依赖）。

- **长度外推与扩展路线**：训练长度之外继续沿用原映射会出现未见相位组合，仅调大 `max_position_embeddings` 不能保证长文本质量。常见路线包括调整基频 `theta`、位置插值（PI，如位置除以缩放因子 `s` 将新位置压回训练区间，代价是相邻相位间距被压缩）、频率相关缩放（如 NTK / YaRN）以及长文本继续训练，且均需同时在短文本与目标长文本上重新评测。

### 3.6 多头潜在注意力（MLA，§4.2 · Q5 & Q6）

- **设计动机**：所有注意力的 `K` 与 `V` 均由同一隐藏状态 `x_t` 投影生成，多头表示存在低秩冗余。相较于 GQA 通过共享 KV 头直接减少头数，MLA 将历史内容状态压缩为低维潜在向量 `c_t`（`latent_dim`）并单独保留少量 RoPE 位置分量 `k_t^R`（`rope_dim`），在显著降低推理 KV Cache 的同时保留各头独立的投影视角（主要优化对象为动态 **KV Cache 显存** 而非静态模型参数）。
- **解耦 RoPE**（内容线 + 位置线）：若对解压后的键 $k_i = c_i W_{UK}$ 施加位置相关旋转矩阵 $R_i$，则点积中会出现 $q_t R_i^T W_{UK}^T c_i^T$，由于 $R_i^T$ 随历史位置 `i` 变化且矩阵乘法不满足交换律，$W_{UK}^T$ 无法与 $q_t$ 合并。MLA 将查询与键拆分为无位置旋转的内容段 `nope` 与带 RoPE 的位置段 `rope`，利用拼接向量内积的可加性计算总分：

$$
s_{t,i} = \underbrace{(q_t^C W_{UK}^T)\, c_i^T}_{\text{内容线：可矩阵吸收}} + \underbrace{q_t^R (k_i^R)^T}_{\text{位置线：已预计算 RoPE}}
$$

- **矩阵吸收与维度推导**（单头示例：`T = 1000`、`d_latent = 32`、`d_v = 64`、`D = 128`）：
  - **重建路径**：先展开 $V = C W_{UV}$（`[1000, 32] @ [32, 64]` → `[1000, 64]`），再算 $P_t V$（`[1, 1000] @ [1000, 64]` → `[1, 64]`）与 $\text{out}_t W_O$（`[1, 64] @ [64, 128]` → `[1, 128]`）。
  - **矩阵吸收路径**：利用结合律改写为 $(P_t C)(W_{UV} W_O)$——先算 $P_t C$（`[1, 1000] @ [1000, 32]` → `[1, 32]`）消去长度维 `T`，再乘可提前合并的固定权重 $W_{UV} W_O$（`[32, 128]`）得到 `[1, 128]`，全程不物化带 `T` 维的完整 `V`。
- **单 token 缓存字节对照**（`ARCH-MLA` 默认配置：`H = 16, H_kv = 4, d_h = 64, d_latent = 256, d_rope = 32, b = 2`）：

| 表示模式 | 保存元素公式 | 单 token 元素数 | 单 token 字节数 | 相对 MHA 比例 |
| :--- | :--- | :---: | :---: | :---: |
| **MHA** | `2 × H × d_h` | `2048` | `4096 B` | `100%` |
| **GQA** | `2 × H_kv × d_h` | `512` | `1024 B` | `25.00%` |
| **MLA** | `d_latent + d_rope` | `288` | `576 B` | `14.06%` |

- **工程权衡提示**：`ARCH-MLA` 的 PyTorch GPU 实验（Step 5.4）表明，吸收路径虽降低了部分峰值显存，但未做算子融合时耗时可能高于重建路径，因此存储大小、数值等价性与实际延迟须分别测量。

### 3.7 局部滑动窗口与稀疏注意力（§4.3 · Q7 & Q8）

- **访问范围 vs KV 表示**：MHA / GQA / MLA 解决的是“每个历史词元怎么存”，而局部滑动窗口与稀疏注意力解决的是“每个查询允许看哪些历史词元”，二者正交可组合。
- **三种访问模式对比**：

| 访问模式 | 单层直接可见范围 | 理论连接复杂度 | 远程信息到达方式 | 代表设计 / 模型 |
| :--- | :--- | :---: | :--- | :--- |
| **稠密因果注意力** | 全部历史位置 `0..q` | `O(L²)` | 单层一步直达 | 标准 Transformer、LLaMA |
| **局部滑动窗口** | 最近 `w` 个位置（含自身） | `O(L · w)` | 依赖多层逐层接力 | Mistral 7B、Gemma 2（交替滑窗+全注意） |
| **规则块 / 动态稀疏** | 局部近邻块 + 少量远程捷径块 | 取决于激活块数 | 远程命中时一步直达 | BigBird / Longformer（规则）、DeepSeek NSA / MoBA（动态） |

- **多层局部滑窗感受野与传播层数**：单层窗口大小为 `w` 时，每个 token 最多向前多看 `w - 1` 步；堆叠多层后信息逐层向后传递，距离为 `d` 的两个位置完成信息传递至少需要：

$$
N_{\text{layers}} = \left\lceil \frac{d}{w - 1} \right\rceil \quad (d > 0,\; w > 1)
$$

当 `d = 0` 时需要 `0` 层；当 `w = 1` 且 `d > 0` 时每层仅看自身，信息无法跨位置传播（返回 $\infty$）。

- **规则块稀疏与动态稀疏的区别**：
  - **规则块稀疏**（如 BigBird、Longformer）：按固定规则划分 `block_size × block_size` 块（对齐 GPU 矩阵计算粒度），组合局部近邻块、全局锚点块（Attention Sink 块 `0`）与跨步/随机远程块；当序列长度 `L` 不能被 `block_size` 整除时，末尾块按 `min((b + 1) * block_size, L)` 截断；Decoder-only 场景下最终必须与下三角因果掩码按位与，防止对角块右上角或未来块泄露未来信息。
  - **动态稀疏**（如 DeepSeek NSA、MoBA）：并非先固定规则再临时改位置，而是独立路线——先将历史 Key 分块压缩为“块级目录向量”，由当前 Query 动态计算与各目录块的相关性并取 `Top-K` 块，再将结果与局部滑窗、全局压缩分支融合。
- **工程反直觉结论**（显式掩码 ≠ 稀疏加速）：根据 `44_Local_Sliding_and_Sparse_Attention.ipynb` 的 GPU 基准结果，在通用 `F.scaled_dot_product_attention`（SDPA）上直接传入显式 `[L, L]` 布尔掩码，在 `L = 2048` 时反而比标准因果路径慢约 `3.52×`、峰值显存从 `14.06 MB` 升至 `22.00 MB`。原因在于通用路径仍会分配并扫描完整 `[L, L]` 掩码张量；要将理论连接数减少转化为真实提速，必须配合专用块稀疏内核（如 FlashAttention 滑窗内核、Triton 块稀疏内核或 PyTorch FlexAttention）。

---

## 4. 本仓手写源码对照与实测验证（CPU 离线）

### 4.1 已提交核心组件

| 模块 | 文件路径 | 核心职责与接口要点 | 对应提交 |
| :--- | :--- | :--- | :---: |
| 注意力组件 | [`src/minillm/model/attention.py`](../../src/minillm/model/attention.py) | 实现 `repeat_kv`、`build_bool_causal_mask` 与 `GroupedQueryAttention`；对齐布尔掩码（`True` 允许）、全遮蔽行防 `NaN` 保护及未扩展 `H_kv` 缓存存档 | `6ebcfd0` |
| 旋转位置编码 | [`src/minillm/model/rope.py`](../../src/minillm/model/rope.py) | 实现 `precompute_freqs_cis`、`reshape_for_broadcast` 与 `apply_rotary_emb`；内部升 `FP32` 复数旋转后恢复原 `dtype`，兼容 GQA（`H_q != H_kv`） | `944dede` |
| MLA 潜在注意力 | [`src/minillm/model/mla.py`](../../src/minillm/model/mla.py) | 实现 MHA / GQA / MLA 单 token 缓存字节账本 `cache_bytes_per_token`，及单头内容分支重建 vs 矩阵吸收等价类 `SingleHeadMLAContent` | `2ce04d6` |
| 滑窗与稀疏注意力 | [`src/minillm/model/sparse_attention.py`](../../src/minillm/model/sparse_attention.py) | 实现 `build_local_causal_mask`、`build_block_sparse_mask`（含奇数截断与因果过滤）、`summarize_access`、`min_local_propagation_layers` 及 `SparseMaskAttention` | `5c098ac` |

### 4.2 实测验证记录与结论边界

- **运行环境**：MacBook Pro（Apple Silicon，`CPU`，`uv` 管理的 `.venv` 环境）。
- **验证 1 · MHA / GQA / MQA 与 KV Cache**：
  - 复现命令：`uv run python src/minillm/model/attention.py`
  - 固定参数：`B = 2, S = 16, D_MODEL = 128, H = 4, FP32`（随机种子 `42`）。
  - 实测输出：`✅ GroupedQueryAttention 验证全部通过！KV Cache 字节: MHA=32768, GQA=16384, MQA=8192`
  - 覆盖项：输出形状与头数契约、字节比例（`1 : 1/2 : 1/4`）、`Prefill + Decode` 单步解码与完整前向等价性、因果隔离（修改未来词元不改变位置 `0` 输出）、全 `False` 遮蔽行前向输出归零且反向梯度有限无 `NaN`、非法配置拦截。
- **验证 2 · RoPE 旋转性质与相对位置不变性**：
  - 复现命令：`uv run python src/minillm/model/rope.py`
  - 实测输出：`✅ RoPE 验证全部通过！dot(1,3)=2.079454, dot(5,7)=2.079454（相对距离均为 2）`
  - 覆盖项：频率表 `[S, D/2]` 形状与位置 `0` 恒等、旋转保模长、相对位置平移不变性（`dot(1, 3) == dot(5, 7)`）、GQA（`H_q = 4, H_kv = 2`）与 `FP16` 精度保持、奇数 `head_dim` 拦截。
- **验证 3 · MLA 字节账本与矩阵吸收数值等价**（最简机制版）：
  - 复现命令：`uv run python src/minillm/model/mla.py`
  - 固定参数：字节账本 `H = 16, H_kv = 4, d_h = 64, d_latent = 256, d_rope = 32, b = 2`；等价验证 `B = 2, T = 16, D = 128, d_latent = 32, d_h = 64, FP32`（随机种子 `42`）。
  - 实测输出：`✅ MLA 验证通过！单 token 缓存字节: MHA=4096, GQA=1024, MLA=576 | 重建 vs 吸收 max_diff=1.34e-07`
  - 覆盖范围说明：本脚本聚焦机制最简验证（未包含输入降维 `W_DKV` + `RMSNorm`、多头并行解耦 RoPE、Query 低秩压缩及融合 CUDA 算子；完整多头解耦版留待复现 DeepSeek 时实现）。
- **验证 4 · 局部滑动窗口与规则块稀疏掩码、连接账本与窗口外零泄露**：
  - 复现命令：`uv run python src/minillm/model/sparse_attention.py`
  - 固定参数：连接账本 `L = 8`（稠密 vs 滑窗 `w = 3` vs 块稀疏 `block_size = 2`）；奇数截断 `L = 7, block_size = 2`；前向扰动验证 `B = 2, L = 6, D = 16, H = 4, w = 3, FP32`（随机种子 `42`）。
  - 实测输出：`✅ 稀疏注意力验证通过！L=8 允许连接数: 稠密=36(56.2%), 滑窗w=3=21(32.8%), 块稀疏=20(31.2%) | 窗口外扰动 diff=0.0e+00`
  - 覆盖项：局部滑窗因果与边界校验、块稀疏奇数长度截断与未来块拦截、三模式连接账本统计、跨层传播层数（含 `d = 0` 与 `w = 1` 不可达）以及修改窗口外 token 对目标位置输出的零泄露验证。
- **结论边界**：上述验证覆盖 CPU 离线机制与数值契约，**不包含** CUDA 专用稀疏 Kernel 实测延迟、真实峰值显存及长上下文任务质量评测（对应 `71` / `78` 号 GPU Benchmark Notebook）。

![mla_verify](./assets/mla_verify.png)

![sparse_attention_verify](./assets/sparse_attention_verify.png)
