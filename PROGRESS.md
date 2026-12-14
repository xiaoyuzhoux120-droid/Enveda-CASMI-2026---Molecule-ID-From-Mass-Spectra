# PROGRESS — 统一实验与误差分析流水线（分支 claude/admiring-davinci-yaiw3i）

> 恢复工作时先读“下次从哪里继续”。实验命令与数值见 `EXPERIMENT_LOG.md`。

## 状态：第三轮（围绕 0.495 最佳方案的增量优化）完成，待真实校准与人工提交决策（2026-12-14）

### 第三轮（详见 `docs/ROUND3_FRP5_OPTIMIZATION_20261214.md`、`kaggle_frp5/README.md`）

| 项 | 状态 | 产出 |
|---|---|---|
| R3-A 最佳基线证据 | 完成（待在线核实） | 0.495 = `casmi26-nightly-frp5-20261119`，提交 58552147；还原到 `kaggle_frp5/baseline/`，附每个 cell 的 sha256 |
| R3-B overlay v2 | 完成 | `kaggle_frp5/overlay_v2.py`：baseline 预设与原 cell 27 逐字节一致；质量守卫、评分口径去重、加权熵 TAU 0.70 |
| R3-C 变体与校准 | 完成 | 5 个变体 notebook、真实挂载库校准 notebook（需手动运行）、支配关系分析 |
| R3-D 层审查与文档 | 完成 | `reports/frp5_overlay/layer_review/`（F1–F5）；83 项测试 OK（1 skip） |

检查点：基线 notebook sha256 `9e1e1cfd…`；变体与 overlay 源码的哈希见 `kaggle_frp5/variants/manifest.json`。
本轮没有真实数据上的新分数；所有合成测试只验证行为。

## 第二轮状态：验收完成（2026-12-14）；第一轮见下表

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

## 第四轮（cell 21/22 F2–F4、guarded 断言核查）

| 项 | 状态 | 产出 |
|---|---|---|
| F2 cell 22 不可解析/评分口径重复条目 | 在真实 cell 源码上复现；可回退修复 `PXM_F2_FILTER` | `kaggle_frp5/cell_patches.py`，变体 `cell22fix_resilient` |
| F3 cell 21 失水加合物 | 复现；补丁已实现但**明确排除**（会移动第 1 名，无校准） | `MASS_WATER_ADDUCTS`（默认关闭） |
| F4 LOTUS 第一张谱 nm | 复现；可回退修复 `PXM_F4_FIRST_FINITE_NM` | 同上 |
| guarded“不会降低 MRR” | **不成立为无条件结论**：带电/成盐写法会被旧守卫误拦（已修：去电荷最大片段质量）；标签错误仍是代价情形；不可解析参考不再提升 | `overlay_v2.py`，`GuardConditionTests` |
| 挂载数据校准入口 | 交付，**未实测** | `adduct_mass_calibration.py`，并入 `calibration/` notebook cell 4 |
| 测试 | 93 项 OK（skip 1） | 见 `docs/ROUND4_CELL21_22_GUARD_20261214.md` |

无任何真实数据新结果；未运行 Kaggle，未提交，未读凭据。

## 阻塞与未完成

- **真实数据不可用**：容器内没有 `data/train.parquet`、COCONUT、PubChemLite，也没有 Kaggle 凭据。所有数值都来自合成数据。
- 未在 Kaggle 核对确定性模式；冻结神经配方已接入但仓库无真实 checkpoint；`real_*.json` 与 `real-audit` 未在真实数据上运行。
- 按要求未改 main、未合并、未创建或提交 Kaggle 预测、未使用付费算力。

## 下次从哪里继续

- 第四轮后：校准 notebook 现在还输出 `adduct_mass/`；判读规则见 `docs/ROUND4_CELL21_22_GUARD_20261214.md` 第 3 节。变体候选新增 `cell22fix_resilient`（风险最低，但无榜单结果）。

- 第三轮后：先在 Kaggle CPU 上手动运行 `kaggle_frp5/calibration/` 的 notebook，把输出放到 `reports/frp5_overlay/real/`；再决定是否提交变体（建议顺序 resilient → guarded_resilient → entropy070_resilient）。比赛最终截止 2026-12-14 23:59 UTC。

0. 首选：在 Kaggle 已有环境手动运行 `kaggle_audit/casmi_offline_audit.ipynb`（说明见 `kaggle_audit/README.md`），或在本地有数据时运行 `python -m casmi_exp real-audit --data-dir data --external <coconut> [--recipe <final_selection.json>]`。
1. 放入真实数据：`data/train.parquet`、`data/test.parquet`、`external/coconut_structures.parquet`（命令见根 README）。
2. 依次运行 `docs/EXPERIMENT_PIPELINE_20261214.md` 第 6 节的“有真实数据后”命令，先做 `audit-copies` / `audit-keys`。
3. 按第 7 节清单推进；每次运行自动追加 `artifacts/exp_runs/experiment_log.csv`。
