# DataPilot-LoRA：第一次 PAI-DLC LoRA 训练

这份说明对应仓库里的 `training/run_dlc_lora.sh`。它不是在本机运行，
而是由 PAI-DLC 在一个单机单卡 GPU 容器里执行。

## 训练前的两项确认

1. 在阿里云 **费用与成本 → 我的试用** 中确认存在“模型训练 PAI-DLC”的
   `100 CU·H` 试用额度，且状态可用。没有这一项不要提交任务。
2. 默认 OSS Bucket 已在 PAI 工作空间中。OSS 只保存最终的 LoRA adapter、
   日志和数据划分清单；大体积的 BIRD 和 Qwen 下载缓存留在临时训练盘，
   避免把大文件长期存入 OSS。

## DLC 页面填写值（第一轮：烟雾训练）

1. 单击 **分布式训练（DLC）→ 新建任务**。
2. 名称：`datapilot-lora-smoke`。
3. 框架：选择 **PyTorch**；节点数：`1`；GPU：`1`。
4. 资源来源：只选择页面明确标识为 **免费试用 / 免费资源类型** 的规格。
   不要选择“后付费”“按量付费”“竞价”或任何未标免费试用的规格。
5. 镜像：选择 PAI 官方 PyTorch GPU 镜像，优先 Python 3.11 + CUDA 12.1
   或更新版本。不要自行购买镜像。
6. 代码配置：本地上传 `datapilot-lora-dlc-code.zip`（不要上传 `.env`），并把代码
   挂载路径设为 `/mnt/code`。训练命令从该挂载路径读取 ZIP，再手动解压。
7. 存储挂载：选择默认 OSS Bucket，新建目录 `datapilot-lora-output`，挂载路径填
   `/mnt/output`。它是结果目录，保持可写。
8. 启动命令：

   ```bash
python3 -m zipfile -e /mnt/code/datapilot-lora-dlc-code.zip /root && CODE_ROOT=/root/datapilot-lora bash /root/datapilot-lora/training/run_dlc_lora.sh
   ```

9. 环境变量增加一项：`RUN_MODE=smoke`。
10. 点击提交后只观察日志，不需要开任何 EAS 服务。日志出现
    `Adapter and logs saved to:` 才算一次成功训练。

`smoke` 仅用 96 条 **BIRD Train** 样本跑 1 个 epoch，目的是验证 GPU、模型
下载、数据转换、LoRA 和 OSS 保存链路。它不产生可写进简历的效果指标。

## 第二轮：正式训练

烟雾训练成功后，复制该任务，只改两处：

- 名称改为 `datapilot-lora-formal`。
- 环境变量 `RUN_MODE=formal`。

正式训练会使用官方 BIRD Train 的全部训练记录，按固定随机种子 42 划分 90% 训练 /
10% 验证；BIRD Mini-Dev 完全不参与训练，保留到最后评测。

## 本项目运行时做了什么

1. 下载官方 BIRD Train：其中包含数据库以及问题、证据、标准 SQL。
2. 用真实 SQLite 表结构把每条数据转换为 `system + schema + question + SQL` 的
   `messages` 格式。
3. 使用 Qwen3-4B-Instruct-2507 的 LoRA 训练，只更新小型 adapter，不改基础模型。
4. 将 adapter、训练日志和数据切分清单保存到 OSS。

Mini-Dev 是“考试题”，而 `bird23-train-filtered` 是“练习册”；二者混用会造成
数据泄漏，所以脚本中有硬性拦截。
