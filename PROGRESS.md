# PROGRESS — 统一实验与误差分析流水线（分支 claude/admiring-davinci-yaiw3i）

> 恢复工作时先读“下次从哪里继续”。实验命令与数值见 `EXPERIMENT_LOG.md`。

## 状态：第二轮验收完成（2026-12-14）；第一轮见下表

| 阶段 | 状态 | 产出 |
|---|---|---|
| 0 环境 | 完成 | `.venv`（Python 3.12）；原 30 项测试通过 |
| 1 管线映射与审计 | 完成 | `docs/PIPELINE_MAP_20261214.md`（F1–F8） |
| 2 统一配置与入口 | 完成 | `casmi_exp/`，`configs/exp/` |
| 3 误差分组 | 完成 | 每次运行的 `error_groups.csv`、`failure_modes.csv`、PNG；`compare_*` 跨运行对比 |
| 4 基线与消融 | 完成（仅合成数据） | `reports/exp_20261214_synthetic/`，33 次运行 |
| 5 修复、测试、文档 | 完成 | 三个历史脚本新增默认关闭的 `deterministic` / `--exclude-copies`；42 项测试通过；`docs/EXPERIMENT_PIPELINE_20261214.md` |

## 第二轮（详见 `docs/ROUND2_ENGINEERING_20261214.md`）

| 项 | 状态 | 产出 |
|---|---|---|
| R2-A 边界/加合物/同分/空候选/缺失字段 | 完成 | `tests/test_edge_cases.py`（12 项手算）；不可解析加合物显式标记，不再静默为 0（仅新代码；历史默认不变） |
| R2-B 真实/合成强制分目录 | 完成 | `runlog.data_kind/kind_directory`；混用直接报错 |
| R2-C 冻结神经配方接入统一入口 | 完成（仅合成冒烟） | `casmi_exp/neural.py`；分子隔离检查、checkpoint/特征/配置 hash、同一查询集哈希 |
| R2-D 真实数据一键审计 + Kaggle notebook | 完成（仅合成冒烟） | `real-audit` CLI、`casmi_exp/offline_audit.py`、`kaggle_audit/` |
| R2-E 文档与干净提交重跑 | 完成 | 68 项测试 OK（1 skip：`No prepared data`）；提交 614ba57 干净重跑：`reports/neural_smoke_20261214_synthetic/`、`reports/audit/synthetic/` |

所有第二轮分数均为合成数据，不是比赛提升。未创建 Kaggle 运行、未提交预测、未读凭据、未用付费算力、未改 main。

## 阻塞与未完成

- **真实数据不可用**：容器内没有 `data/train.parquet`、COCONUT、PubChemLite，也没有 Kaggle 凭据。所有数值都来自合成数据。
- 未在 Kaggle 核对确定性模式；冻结神经配方已接入但仓库无真实 checkpoint；`real_*.json` 与 `real-audit` 未在真实数据上运行。
- 按要求未改 main、未合并、未创建或提交 Kaggle 预测、未使用付费算力。

## 下次从哪里继续

0. 首选：在 Kaggle 已有环境手动运行 `kaggle_audit/casmi_offline_audit.ipynb`（说明见 `kaggle_audit/README.md`），或在本地有数据时运行 `python -m casmi_exp real-audit --data-dir data --external <coconut> [--recipe <final_selection.json>]`。
1. 放入真实数据：`data/train.parquet`、`data/test.parquet`、`external/coconut_structures.parquet`（命令见根 README）。
2. 依次运行 `docs/EXPERIMENT_PIPELINE_20261214.md` 第 6 节的“有真实数据后”命令，先做 `audit-copies` / `audit-keys`。
3. 按第 7 节清单推进；每次运行自动追加 `artifacts/exp_runs/experiment_log.csv`。
