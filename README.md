# QwenSQL: Qwen3 LoRA 微调与可执行 Text-to-SQL Agent

将自然语言数据问题转换为可安全执行的 SQLite SQL，并返回真实查询结果。

> 当前默认配置：**完整 Schema + Qwen3-4B-Instruct LoRA + 只读 SQL 安全检查 + SQLite 执行**。

## 1. 项目解决什么问题？

用户只需用自然语言提问，例如：

> How many games are in the game table?

系统会读取当前数据库的表结构（Schema），由经过 LoRA 微调的 Qwen 生成 SQL，校验只读安全性，并在 SQLite 中实际执行查询。

```mermaid
flowchart LR
    A[自然语言问题] --> B[Schema 注入]
    B --> C[Qwen3 + LoRA]
    C --> D[SQL 安全校验]
    D --> E[SQLite 只读执行]
    E -->|执行失败| F[携带报错单次修复]
    F --> D
    E -->|成功| G[结果与可审计报告]
```

```text
用户问题
  -> 读取数据库 Schema
  -> Qwen + LoRA 生成 SQL
  -> SELECT-only 安全检查
  -> SQLite 执行
  -> 返回结果、错误信息与可审计 JSON 报告
```

## 2. 核心能力

- **Text-to-SQL LoRA 微调**：支持基于 BIRD Train 的大规模、固定切分进行 Qwen LoRA SFT。
- **完整 Schema 默认策略**：将当前数据库的全部表和字段提供给模型，避免漏表、漏字段和 JOIN 路径信息缺失。
- **Hybrid Schema RAG（可选模块）**：关键词检索、BGE 语义检索、关系路径补全和候选 JOIN 提示。
- **安全工具执行**：只允许单条 `SELECT` / `WITH ... SELECT`，拦截 `DELETE`、`DROP`、`UPDATE` 等写入或破坏性 SQL。
- **一次受限修复**：执行失败时，把 SQLite 的具体报错交给模型，至多重试一次，避免无限循环。
- **执行级评测**：模型 SQL 和官方 SQL 在相同 SQLite 数据库执行，以结果行一致性而不是 SQL 字符串相似度判定正确。

## 3. 实验结果与工程决策

### 主实验：1414 题固定留出评测

主实验已完成。为避免训练数据泄漏，项目从官方 **BIRD Train** 的可执行只读 SQL
记录中按随机种子 `20260814` 固定划分：75% 用于 LoRA 训练、10% 用于开发集
checkpoint 选择、15%（**1414 题**）仅用于最终评测。

- 模型输入：仅含 Schema、问题和业务提示，**不含标准 SQL**；
- 对照原则：Base Qwen 与 Qwen + LoRA 使用同一批 1414 题、完整 Schema、`temperature=0`
  和同一个 SQLite 执行评测器；
- 指标：将模型 SQL 与标准 SQL 分别在同一 SQLite 数据库执行，以返回结果行一致性判定正确；
- 边界：这是 BIRD Train 的记录级固定留出评测，不是 BIRD 官方隐藏测试集或公开榜单成绩。

| 方案 | 正确题数 | 严格执行准确率 |
| --- | ---: | ---: |
| 原始 Qwen + 完整 Schema | 495 / 1414 | 35.01% |
| Qwen + LoRA + 完整 Schema | **565 / 1414** | **39.96%** |

LoRA 在同一固定留出集上多答对 **70 题**，净提升 **4.95 个百分点**；其中 150 题由错误变为正确，80 题由正确变为错误。项目保留逐题 Base/LoRA 执行报告、切分清单、测试集哈希和汇总 JSON，便于复核与错误归因。

### 小规模消融：51 题固定验证

该组实验用于验证完整 Schema 与 Schema RAG 的不同上下文策略：

- 数据来源：官方 **BIRD Train**；
- 固定抽样：随机种子 `42`，先固定抽取 512 条可执行的只读 SQL 记录；
- 训练 / 验证：其中 461 条用于 LoRA SFT，51 条固定为验证集；
- 指标：Base Qwen 与 Qwen + LoRA 在**同一批 51 题、相同完整 Schema、相同解码参数与同一 SQLite 执行器**上比较严格执行准确率；
- 边界：这是一组 in-domain 固定验证，适合验证工程流程与方案变化，**不是 BIRD 官方隐藏测试集，也不等同于公开榜单成绩**。

| 方案 | 严格执行准确率 | 结论 |
| --- | ---: | --- |
| 原始 Qwen + 完整 Schema | 18/51 = 35.3% | 基线 |
| Qwen + LoRA + 完整 Schema | **20/51 = 39.2%** | 当前默认方案 |
| Qwen + LoRA + Hybrid Schema RAG | 17/51 = 33.3% | 未超过完整 Schema |
| RAG 上下文对齐 LoRA | 16/51 = 31.4% | 当前数据条件下仍低于完整 Schema |

在当前项目版本中，**完整 Schema + LoRA** 是默认上线配置；Hybrid Schema RAG 保留为可切换的研究模块和消融实验，不以“用了 RAG”代替真实效果结论。

### 大规模固定留出实验的复现方式

项目提供 `training/run_bird_heldout_lora_comparison.sh`。它会对 BIRD Train 的只读 SQL
记录执行一次固定的 75% / 10% / 15% 切分：

```text
75% 训练集：更新 LoRA 参数
10% 开发集：训练器选择 checkpoint
15% 固定留出测试集：最后分别测试 Base Qwen 与 Qwen + LoRA
```

测试集的模型输入只含 Schema、问题和业务提示；标准 SQL 被隔离在评测文件中，推理结束后
才执行 SQLite 结果比对。脚本会保存切分随机种子、测试题哈希、Base/LoRA 逐题报告和汇总
JSON。README 中的 1414 题主实验结果即由该脚本生成；后续重跑时，应以新生成的汇总
JSON 覆盖旧结果，而不是预先填写预期指标。

这是 **BIRD Train 记录级固定留出评测**：题目不进入 LoRA 训练，但不同切分可能共享同一
数据库。因此它可说明项目在相同任务分布上的泛化，不能写成 BIRD 官方隐藏测试集或榜单成绩。

### 为什么保留 RAG，但不把它设为默认？

Schema RAG 已实现并完成消融实验，但在当前 BIRD 固定验证集上，数据库表数量相对有限，筛表可能遗漏必要字段或 JOIN 路径，从而导致 SQL 执行错误。

因此本项目采用下面的真实工程策略：

```text
单库表数量有限 / Schema 可放入上下文
  -> 使用完整 Schema（默认，当前验证集最优）

超大数据库 / 表数量很多 / 上下文受限
  -> 可切换 Hybrid Schema RAG，压缩候选表和 JOIN 路径
```

这不是删除 RAG，而是用对照实验决定它的使用边界。

## 4. 一次端到端 Agent 演示

已在 `video_games` SQLite 数据库成功执行：

```text
Question: How many games are in the game table?
Schema mode: full (8 tables)
Generated SQL: SELECT COUNT(game_name) FROM game
SQLite result: [[1317]]
Final status: SUCCESS
```

每次运行都会保存：输入提示、模型预测、SQL 执行尝试和最终 `agent-report.json`，便于审计与复盘。

## 5. 目录说明

```text
app/
  baseline_sql_agent.py             # Schema 读取、只读 SQL 守卫、SQLite 执行
  prepare_bird_train_data.py        # BIRD Train -> SFT 数据；显式阻止 Mini-Dev 进入训练
  prepare_bird_heldout_experiment.py # 固定 Train/Dev/Test 切分；测试输入不含标准 SQL
  evaluate_bird_heldout_execution.py # 大规模固定留出集的 SQLite 执行评测
  summarize_bird_heldout_comparison.py # Base/LoRA 逐题同集对比和汇总
  run_lora_sql_agent.py             # 最终 Agent 编排：Schema -> LoRA -> 执行 -> 一次修复
  prepare_independent_sqlite_eval.py # Mini-Dev 推理集准备；将标准 SQL 与模型输入隔离
  evaluate_independent_execution.py # Mini-Dev 执行结果比对
  evaluate_bird_execution.py        # 严格执行准确率评测
  hybrid_schema_retriever.py        # 关键词 + 语义 + 关系路径的 Schema RAG
  semantic_schema_retriever.py      # BGE 语义检索
training/
  run_dlc_lora.sh                   # PAI-DLC LoRA 训练脚本
  run_bird_heldout_lora_comparison.sh # DSW 一键训练、Base/LoRA 双评测和汇总
  BIRD固定留出实验说明.md            # 实验边界、指标和简历表述规则
  run_rag_aligned_lora.sh           # 检索上下文对齐训练实验
  run_official_minidev_oss_evaluation.sh # 从官方 GitHub + 阿里云 OSS 获取 Mini-Dev 后评测
data/
  demo_mini_dev_do_not_train.jsonl  # Mini-Dev 隔离示例，不能进入训练
```

## 6. 在 PAI-DSW 运行最终 Agent

以下命令使用当前表现最佳的完整 Schema + LoRA 配置：

```bash
cd /mnt/workspace && \
python3 -m app.run_lora_sql_agent \
  --adapter /mnt/workspace/medium/adapter-v1/v0-20260807-144616/checkpoint-110 \
  --db /root/datapilot-work/20260806T074609Z-smoke/bird/train/train_databases/video_games/video_games.sqlite \
  --question "How many games are in the game table?" \
  --schema-retrieval full \
  --max-schema-tables 0 \
  --max-repairs 1 \
  --output-dir /mnt/workspace/final-agent-runs \
  --modelscope-cache /mnt/workspace/modelscope-cache
```

## 7. 复现主实验（PAI-DSW A10）

本仓库只提交代码与小型示例，不提交 BIRD 数据、模型权重或 LoRA checkpoint。
在已具备 GPU、Python、`ms-swift` 和 SQLite 的 PAI-DSW 环境中，可按以下方式复现
固定留出实验。首次运行会下载 BIRD Train（约 8.8 GB）；后续会优先复用工作空间中的缓存。

```bash
cd /mnt/workspace
git clone https://github.com/<your-github-id>/QwenSQL-Agent.git
cd QwenSQL-Agent

export PROJECT_ROOT="$PWD"
export WORKSPACE_ROOT=/mnt/workspace
export MODELSCOPE_CACHE=/mnt/workspace/modelscope-cache

bash training/run_bird_heldout_lora_comparison.sh
```

脚本会依次完成：读取或下载 BIRD Train、固定 75%/10%/15% 切分、LoRA 训练、Base Qwen
与 Qwen + LoRA 的成对推理、SQLite 执行评测，以及最终汇总。输出目录中的
`experiment-summary.json` 是唯一用于读取结果的正式汇总文件。

## 8. 固定留出评测协议

```text
BIRD Train（仅 SELECT / WITH）
  -> 75% LoRA 训练
  -> 10% 开发集选择 checkpoint
  -> 15% 固定留出集：Base Qwen 与 Qwen + LoRA 同题、同输入、同执行器对比
```

完整 Schema、解码参数（`temperature=0`）、SQLite 只读守卫和执行评测器在 Base 与 LoRA
两侧保持相同；唯一变化是是否加载 LoRA Adapter。

## 9. 当前状态与下一步

- [x] BIRD Train 数据准备与 SQLite 执行评测
- [x] Qwen 基线与 LoRA 对照实验
- [x] Hybrid Schema RAG 实现和消融实验
- [x] 完整 Schema + LoRA Agent 端到端演示
- [x] 512 条固定抽样上的 LoRA 训练（461 条）与验证（51 条）
- [x] 51 题固定验证上的 Base / LoRA / Schema RAG 消融对照
- [x] 1414 题固定留出集上的 Base / LoRA 成对执行评测（35.01% -> 39.96%）
- [x] GitHub README、架构图和复现说明
- [ ] 将源码发布到公开 GitHub 仓库
- [ ] 完善简历/面试材料

## 10. 简历表述（基于已完成的 1414 题固定留出评测）

> 构建可执行 Text-to-SQL Agent：基于 Qwen3 LoRA 将自然语言问题转换为 SQLite SQL，结合完整 Schema、只读 SQL 安全校验、一次错误修复与真实数据库执行闭环；在 BIRD Train 固定留出的 1414 题测试集上，将严格执行准确率由 35.01%（495/1414）提升至 39.96%（565/1414）。实现 Hybrid Schema RAG（关键词、语义检索、关系路径与 JOIN 提示）并完成消融实验，根据结果选择完整 Schema 作为默认策略。

> 面试时需补充说明：该实验按 BIRD Train 记录级 75% / 10% / 15% 固定切分，1414 题仅用于最终评测；结果用于项目验证，不宣称为 BIRD 官方排行榜成绩。

## License and dataset

本仓库不提交 BIRD 数据库、官方数据集、模型权重、LoRA checkpoint、API Key 或云端运行产物。使用 BIRD、Qwen 和相关工具时，请遵循各自许可证与使用条款。
