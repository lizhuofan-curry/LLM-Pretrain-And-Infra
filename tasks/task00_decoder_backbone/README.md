# Task 0 · 解码器主干与训练起点

> **返回导航**：[README.md](../../README.md) | **打卡 Issue**：[hugging-infra#343](https://github.com/datawhalechina/hugging-infra/issues/343) | **官方教程**：[Datawhale hugging-infra](https://github.com/datawhalechina/hugging-infra) · [01_transformer_decoder.md](https://github.com/datawhalechina/hugging-infra/blob/main/topic_discussion/llm_architecture_evolution/01_transformer_decoder.md) | **截止时间**：见 [根 README 打卡表](../../README.md#-一hugging-infra-架构与训练打卡)

---

## 1. 核心问题

输入序列怎样经由仅解码器（Decoder-only）架构映射为词表分布预测，并与监督目标构成交叉熵损失以驱动参数更新？

---

## 2. 理论问答整理（4.1 + 4.2 + 4.3）

### 2.1 最小打卡要点（Q1 ~ Q4）

- **Q1：大语言模型如何预测下一个 Token？**
  - 输入文本首先经由 **Tokenizer** 切分为 Token 并映射为离散词表 ID，经 **Embedding** 查表与位置编码后输入 **Decoder-only** 主干，输出未归一化的词表打分 `logits`（形状 `[B, T, V]`）。
  - 训练阶段以 **Next-Token Prediction** 为目标，将长度 `T + 1` 的序列做单次移位对齐，通过交叉熵损失与反向传播不断逼近真实下一词的条件概率分布；推理阶段则采用**自回归生成**（Autoregressive Generation），将每步采样得到的 Token 拼接回序列末尾，循环预测后续词元。

- **Q2：为什么必须设置因果掩码（Causal Mask）？**
  - 解码器需在注意力分数矩阵上施加**下三角因果掩码**，确保位置 `t` 仅能访问 `<= t` 的历史 Token。
  - 若训练阶段能够提前看见未来 Token（如处理“吃了”时看见“一个苹果”），将引发严重的**信息泄漏**（模型直接抄袭未来答案导致训练 Loss 虚低、无法学到序列推理规律），并破坏**训练与推理的一致性**（自回归生成时未来词元尚未产生、根本不可见，上线推理会彻底退化）。

- **Q3：Attention 与 FFN 在 Decoder Block 中的分工是什么？**
  - **Attention（自注意力）**：负责**跨 Token 维度的上下文信息交互**（例如使代词“它”关联前文可见的“苹果”），依据相关性聚合历史上下文表示。
  - **FFN / SwiGLU（前馈网络）**：在**单个 Token 自身的特征通道维度**上独立执行非线性特征变换与知识重组，不跨越序列位置。
  - 两者先“汇聚上下文情报”再“逐位置深度加工”，形成互补：缺少 Attention 则上下文孤立，缺少 FFN 则缺乏非线性特征拟合容量。

- **Q4：为什么现代 Decoder Block（如 LLaMA3）需要两次归一化与两次残差连接？**
  1. **残差连接（Residual Connection）**：保留主状态干路并累加子层增量更新（`x + Sublayer(Norm(x))`）。前向防止历史特征在深层被覆写丢失；反向传播时提供恒等直通的梯度通路（导数包含恒等项 `1`），缓解深层网络梯度消失。
  2. **归一化（RMSNorm / LayerNorm）**：将隐藏状态的激活尺度约束在稳定区间，防止多层累加引发数值溢出或激活震荡；其中 `RMSNorm` 省去减均值中心化操作，仅沿特征维按均方根缩放（工程实现中内部升至 `FP32` 归约后再还原输入精度）。
  3. **两次 Norm 与两次残差的必要性**：LLaMA3 采用 **Pre-Norm** 结构，第一次 `RMSNorm` 仅规范了送入 Attention 分支的副本，并未改变残差主干 `h` 本身；Attention 更新量加回主干后形成的中间状态 `h'` 仍可能存在较大的特征尺度偏移，且两个子层关注的特征分布不同，因此进入 FFN 前必须再次独立归一化并接第二次残差连接。

---

### 2.2 扩展问答（4.2 · Q5 ~ Q6）

- **Q5：交叉熵 Loss 如何产生并驱动训练？**
  - 单步交叉熵损失定义为负对数似然 $-\log p(y_{\text{true}})$（非负标量）。当模型给正确答案分配概率为 `0.80` 时，损失约为 `0.223`；若给正确答案的概率仅为 `0.05`，则 $-\log(0.05) \approx 2.996$，**预测越偏离正确答案，Loss 惩罚越大**。
  - 模型通过**前向计算 logits → 交叉熵求损失 → 反向传播（`backward`）计算各层梯度 → 优化器（`step`）沿梯度反方向更新参数**，迭代抬高真实下一词的预测概率。

- **Q6：为什么训练 Loss 下降但验证 Loss 停滞（甚至上升）？如何检验真实泛化？**
  - 这是典型的 **过拟合**（Overfitting）现象：由于模型容量过大、语料不足或缺乏正则，模型记住了训练样本的局部细节与噪声而未抽象出通用语言分布规律。
  - 检验真实泛化应遵循三点：**监控严格无数据泄漏的独立验证集 Loss 与困惑度（PPL）趋势**（防止训练与验证曲线分叉）、确保样本切分按整篇与重复组隔离、并观察全新未见提示词下的生成质量与独立测试集指标。

---

### 2.3 架构稳定性问答（4.3 · Q7）

- **Q7：Pre-Norm / Post-Norm、RMSNorm / LayerNorm 与 ReLU / SwiGLU 对深层稳定性的影响**
  1. **Pre-Norm 与 Post-Norm 差异**：Pre-Norm 将归一化置于子层输入前，残差主干保持无阻断的恒等梯度通道；Post-Norm 在残差相加后对主干归一化，层数加深后主干梯度受多层归一化连乘影响极易衰减或失衡。
  2. **RMSNorm 与 LayerNorm 作用**：二者均沿最后特征维约束激活尺度，防止前向与反向数值发散；`LayerNorm` 使行均值为 `0` 且单位方差，`RMSNorm` 不做中心化而保证单位均方根（计算开销更低）。
  3. **ReLU 与 SwiGLU 作用**：均为非线性激活组件；`ReLU` 直接截断负半轴（易产生神经元死亡），`SwiGLU` 通过平滑门控双分支（`SiLU(gate) * up`）乘性筛选特征，在按 `8/3` 对齐参数量下具备更强表达能力与深层平滑性。
  4. **深层训练对比结论**：在层数很深时，`B（Pre-Norm + LayerNorm + SwiGLU）` 与同属 Pre-Norm 的架构显著优于 `C（Post-Norm）`，后者在 24 层随机探针下已出现底层梯度几乎完全衰减（见第 4 节实测）；而相比 `A（ReLU）`，`SwiGLU` 平滑门控无死区且特征方差更稳健，现代大模型（如 LLaMA3）在此基础上进一步将 `LayerNorm` 替换为更高效的 `RMSNorm`。

---

## 3. 本仓手写源码对照

按仓库单向依赖约定，可复用核心积木沉淀在 `src/minillm/`，本关验证实验放在当前目录：

| 模块 | 文件路径 | 核心职责与验收要点 |
| :--- | :--- | :--- |
| 归一化层 | [`src/minillm/model/norm.py`](../../src/minillm/model/norm.py) | 手写 `RMSNorm`；内部升 `FP32` 计算均方与 `rsqrt`，通过与 `F.rms_norm` 对照、全零输入与 `FP16` 大值不溢出校验 |
| 前馈网络 | [`src/minillm/model/ffn.py`](../../src/minillm/model/ffn.py) | 手写 `SwiGLUFFN`；实现 `8/3` 中间维推导与 `multiple_of=256` 对齐（`4096 -> 11008`），融合 `gate_up_proj` 投影 |
| 批次契约 | [`src/minillm/data/batch.py`](../../src/minillm/data/batch.py) | `build_causal_lm_batch` 对长度 `T + 1` 序列做唯一一次移位，构造 `labels=-100` 忽略掩码与布尔因果/Padding 掩码（`True` 表示允许） |
| 损失归约 | [`src/minillm/training/loss.py`](../../src/minillm/training/loss.py) | `compute_token_loss_sum` 返回有效目标词元损失总和及数量，全 `-100` 边界安全返回零损失且无 `NaN` |
| 实验 1 | [`exp01_llama3_block.py`](./exp01_llama3_block.py) | 对应 `05_LLaMA3_Block_Tutorial`：完成 `LlamaDecoderLayer`、`DecoderStack` 单元测试与 `TinyLlamaLM` 10 步闭环验证 |
| 实验 2 | [`exp02_block_stability.py`](./exp02_block_stability.py) | 对应 `60_Decoder_Block_Stability_Benchmark`：完成 `TODO 1~4` 控制变量门禁与 24 层 A/B/C/Ref 深层梯度实测 |

---

## 4. 实测验证记录（CPU 离线复现）

**运行环境**：MacBook Pro（Apple Silicon，CPU，`uv` 管理的 `.venv` 环境）。

### 4.1 实验 1：LLaMA3 Block 残差顺序与最小训练闭环

- **复现命令**：`uv run python tasks/task00_decoder_backbone/exp01_llama3_block.py`
- **实测结果**：
  - `Decoder Block` 残差更新顺序（`MLP` 接收 `Attention` 更新后的状态）、`StructureNormStub.calls` 计数抓包与全参数梯度连通性测试全部通过；
  - 3 层 `DecoderStack` 顺序累加测试（`0 + 1 + 2 + 3 = 6`）通过；
  - `TinyLlamaLM`（单次数据层移位，`AdamW` `lr=1e-2`）10 步训练 Loss 从 **`2.680784` 下降至 `0.191238`**。

![实验 1 运行截图](./assets/exp01_llama3_block.jpg)

### 4.2 实验 2：门禁契约与 24 层深层梯度对比

- **复现命令**：`uv run python tasks/task00_decoder_backbone/exp02_block_stability.py`
- **实测结果**：
  - 官方 `TODO 1~4`（规格校验、单变量变化校验、配对负载检查、`accept / tune / reject` 裁决）单元测试全部通过；
  - `24` 层（`d_model=64, d_ff=128`）深层前向与反向探针实测如下：

| 模型代号 | 配置组合 | 输出 `std` | 底层梯度 `grad(L0)` | 顶层梯度 `grad(L23)` | 梯度比 `L0 / L23` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **A** | `Pre-Norm + RMSNorm + ReLU` | `3.285` | `4.0025` | `2.1860` | `1.83` |
| **B** | `Pre-Norm + LayerNorm + SwiGLU` | `3.077` | `3.6763` | `1.8632` | `1.97` |
| **C** | `Post-Norm + RMSNorm + SwiGLU` | `1.000` | `0.0000` | `0.0000` | `0.92` |
| **Ref** | `Pre-Norm + RMSNorm + SwiGLU` | `3.061` | `3.6766` | `1.8594` | `1.98` |

- **受控结论**：在 `24` 层深度下，`Post-Norm`（模型 C）的底层与顶层参数梯度几乎完全衰减至 `0`，而所有 `Pre-Norm` 结构（A / B / Ref）的梯度在底层与顶层均保持在 `1.8 ~ 4.0` 的健康尺度；因随机探针尚无独立验证集 Loss，单变量配对门禁（`Ref` vs `C`）按预期给出 `{'decision': 'tune', 'reason': 'paired evidence is incomplete'}`。

![实验 2 运行截图](./assets/exp02_block_stability.png)
