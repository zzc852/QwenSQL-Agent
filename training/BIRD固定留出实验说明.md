# BIRD Train 固定留出 LoRA 对比实验

这是项目的主对照实验，不使用 Mini-Dev。

```text
BIRD Train（只读 SQL）
  ├─ 75%：LoRA 训练
  ├─ 10%：开发集，只用于选择训练 checkpoint
  └─ 15%：固定留出测试集，只在最后分别测试 Base Qwen 与 Qwen + LoRA
```

## 为什么需要三份数据？

- **训练集**：模型在这里看见“问题 + Schema -> 标准 SQL”，LoRA 参数在这里更新。
- **开发集**：用于观察训练过程并由训练器选择 checkpoint。它不能再被当作最终成绩。
- **固定留出测试集**：训练期间没有看过标准 SQL；模型只看到 Schema、问题和业务提示。评测器在生成结束后才执行标准 SQL 比对结果。

因此最终只有一个变量不同：是否加载 LoRA Adapter。模型、输入 Schema、解码参数、SQLite 执行器和评测题完全一致。

## 本次正式训练配置

- 基座模型：`Qwen/Qwen3-4B-Instruct-2507`
- LoRA 目标层：注意力投影 `q_proj`、`k_proj`、`v_proj`、`o_proj`
- LoRA 容量：`rank=16`、`alpha=32`、`dropout=0.05`
- 训练：`learning_rate=5e-5`、`2 epochs`、有效 batch size `16`
- 上下文上限：`4096` tokens

这些参数是在 A10 24GB 单卡约束下选择的保守正式配置：相较于早期小样本 smoke-run 的
`rank=8 + all-linear + 1e-4`，它将容量集中在注意力层，并降低学习率以减小大规模训练时更新过猛的风险。
它是待检验的实验配置，不预设一定优于基线。

## 如何表述结果

这一实验是 **BIRD Train 的记录级固定留出评测**：问题不与训练题重合，但部分数据库可能同时出现于不同切分。因此它可以说明项目在相同任务分布上的泛化，不能称作 BIRD 官方隐藏测试集或公开榜单成绩。

结果产生前，不预设 LoRA 一定提高。最终 `experiment-summary.json` 会记录真实的 Base/LoRA 正确题数、准确率、变化题数和可复现的切分哈希。
