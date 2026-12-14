# 本仓库协作约定（LLM-Pretrain-And-Infra）

- **双线合学三区代码落点**：
  - `src/minillm/{model,data,training}/`：存放 `hugging-infra` 与训练营《大模型预训练》共用的手敲核心可复用组件（仅一份标准实现，配详尽中文教学注释）。
  - `tasks/task00~task06/` 与 `experiments/`：存放 `hugging-infra` 官方 `.md` 笔记、打卡 Q&A、官方 `.ipynb` 复现与对照实验脚本。
  - `pretrain/` 与 `poetry-llm/`：存放训练营章节专属练习（如数据清洗、分布式）及作业一（写诗小模型）完整入口。
- **依赖与接口铁律**：`tasks/`、`experiments/`、`pretrain/`、`poetry-llm/` 仅允许单向 `import minillm`，严禁跨任务或跨章节互相导入；严格遵守根 `README.md` 中的五项核心接口约定。
- **编码与验证**：根目录使用 `uv`（`pyproject.toml`）管理 `.venv`；学习手写代码默认先输出到对话框由用户亲手敲入并验证，确认理解后再整理笔记、跑 Markdown/链接校验（`0 issues`）并推送 `origin/main`。
