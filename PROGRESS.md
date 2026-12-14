# PROGRESS — 统一实验与误差分析流水线（分支 claude/admiring-davinci-yaiw3i）

> 恢复工作时先读“下次从哪里继续”。实验命令与数值见 `EXPERIMENT_LOG.md`。

## 状态：本轮验收完成（2026-12-14）

| 阶段 | 状态 | 产出 |
|---|---|---|
| 0 环境 | 完成 | `.venv`（Python 3.12）；原 30 项测试通过 |
| 1 管线映射与审计 | 完成 | `docs/PIPELINE_MAP_20261214.md`（F1–F8） |
| 2 统一配置与入口 | 完成 | `casmi_exp/`，`configs/exp/` |
| 3 误差分组 | 完成 | 每次运行的 `error_groups.csv`、`failure_modes.csv`、PNG；`compare_*` 跨运行对比 |
| 4 基线与消融 | 完成（仅合成数据） | `reports/exp_20261214_synthetic/`，33 次运行 |
| 5 修复、测试、文档 | 完成 | 三个历史脚本新增默认关闭的 `deterministic` / `--exclude-copies`；42 项测试通过；`docs/EXPERIMENT_PIPELINE_20261214.md` |

## 阻塞与未完成

- **真实数据不可用**：容器内没有 `data/train.parquet`、COCONUT、PubChemLite，也没有 Kaggle 凭据。所有数值都来自合成数据。
- 未在 Kaggle 核对确定性模式；未接入冻结神经配方；`real_*.json` 未运行。
- 按要求未改 main、未合并、未创建或提交 Kaggle 预测、未使用付费算力。

## 下次从哪里继续

1. 放入真实数据：`data/train.parquet`、`data/test.parquet`、`external/coconut_structures.parquet`（命令见根 README）。
2. 依次运行 `docs/EXPERIMENT_PIPELINE_20261214.md` 第 6 节的“有真实数据后”命令，先做 `audit-copies` / `audit-keys`。
3. 按第 7 节清单推进；每次运行自动追加 `artifacts/exp_runs/experiment_log.csv`。
