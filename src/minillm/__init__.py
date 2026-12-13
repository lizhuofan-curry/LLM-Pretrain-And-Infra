"""`minillm` 核心可复用包。

本包为 `LLM-Pretrain-And-Infra` 仓库的统一底层实现，供 `tasks/`、`pretrain/`、
`experiments/`、`poetry-llm/` 与 `tests/` 单向依赖调用：
- `minillm.model`：现代 Decoder-only 模型组件（归一化、位置编码、注意力、FFN/MoE 与主干）；
- `minillm.data`：分词器封装、单次标签移位、有效目标掩码与打包工具；
- `minillm.training`：按有效词元归一的损失、梯度累积、学习率调度与断点续训工具。
"""

__all__ = ["__version__"]
__version__ = "0.1.0"
