# 统一实验与误差分析流水线（2026-12-14）

> **本文件中的全部数值都来自合成数据**（`casmi_exp/synthetic.py`）。它们只用于验证流水线和展示机制，不是比赛分数，也不是真实数据代理指标。
> 本任务没有生成、上传或提交任何 Kaggle 预测。

## 1. 目标与边界

在保留全部历史代码与结果的前提下，补齐可复现的实验入口：统一配置、固定种子、记录配置/版本/数据校验和/指标/耗时，支持已有基线，并输出误差分组 CSV 与图表。审计结论见 [PIPELINE_MAP_20261214.md](PIPELINE_MAP_20261214.md)。

## 2. 新增内容

| 路径 | 作用 |
|---|---|
| `casmi_exp/config.py` | JSON 配置 + 默认值 + `--set a.b=值` 覆盖 + 稳定配置哈希 |
| `casmi_exp/runlog.py` | 固定 `random`/NumPy/torch 种子；记录 git 提交与是否有未提交改动、Python 与包版本、线程变量、数据文件 SHA256（>256 MiB 只哈希前缀并标注 partial）、真实/合成标记；追加 `experiment_log.csv` |
| `casmi_exp/data.py` | known / unknown 协议的查询与库构建；查询帧不含任何标签列 |
| `casmi_exp/methods.py` | `legacy_baseline`、`legacy_consensus`、`legacy_improved`、`legacy_hybrid`（直接调用历史函数）；参数化 `retrieval`；通用加合物解析 |
| `casmi_exp/metrics.py` | 逐分子 MRR@25、Top1/5/10/25、重复/无效/超长列表计数、bootstrap CI、配对差 CI |
| `casmi_exp/analysis.py`, `plots.py` | 方法无关的分子特征、13 个分组维度、失败模式分类、PNG 图 |
| `casmi_exp/runner.py`, `__main__.py` | `run`、`ablate`（单因素，dev 选择、holdout 确认一次）、`suite`、`compare`、`paired`、`audit-keys`、`audit-copies`、`synth` |
| `configs/exp/*.json` | 合成实验配置、真实数据模板（`real_*.json`，本次未运行）、套件 `suite_synthetic.json` |
| `tests/test_casmi_exp.py` | 12 项测试：协议防泄漏、与旧共识检索逐分子一致、确定性模式对输入行序不变、指标边界、运行可复现 |
| `improved.py`, `baseline.py`, `hybrid.py` | 仅新增**默认关闭**的参数：`deterministic`、`--exclude-copies`；默认输出不变 |

每次运行目录包含：`config.resolved.json`、`environment.json`、`metrics.json`（总体指标、CI、数据统计、分阶段耗时）、`per_molecule.csv`、`predictions_keys.csv`、`error_groups.csv`、`failure_modes.csv`、`plots/`。

### 协议

- **known**：同一分子的其它谱可以留在库中。无 `query_source` 时，只选至少 2 条谱的分子，按 `known_query_fraction`（默认 0.5）抽查询谱；有 `query_source` 时与 `improved.py --validation` 相同。
- **unknown**：查询分子的所有谱从库中移除（类 2 代理，同 `coconut_experiment.py`）。
- **labelled_test**：只用于带标签的合成测试集。
- 默认去除与任一查询谱字节相同的库谱（F1）。

### 误差分组维度

谱数、主加合物、加合物是否被识别、电离模式、仪器、质量段、平均峰数、质量窗内候选结构数、真结构是否在库质量窗内、中心质量误差（ppm）、查询来源、首位分数、首二名分差。每组给出 MRR 及 bootstrap CI、Top1/Top10、未找到比例，以及 `loss_share`（该组对总体 1−MRR 损失的贡献比例），便于决定先修哪里。失败模式互斥分为：未识别加合物、库中无该结构、真结构在质量窗外、窗内但未进前 25、排名 2–25、正确首位。

## 3. 合成数据

`python -m casmi_exp synth`：RDKit 组合生成结构（大量同分异构位置异构体），从单键断裂模拟碎片，强度依赖结构环境与碰撞能，并加入 m/z 抖动、丢峰、噪声峰、三种仪器、6 种加合物写法（其中 2 种不在 `ADDUCT_MASS` 中）、跨源字节副本，以及“已知/新颖”两类测试分子和含诱饵的 COCONUT 形状结构库。所有输出目录带 `SYNTHETIC.json`，运行记录中 `data_kind=synthetic`。

主数据（seed 7）：6,000 个库结构、23,188 条谱、400 个测试分子（200 新颖）、9,400 个外部结构；另有 seed 11 数据集用于检验数据随机性。

## 4. 结果（合成数据）

结果目录：`reports/exp_20261214_synthetic/`（运行日志 `runs/experiment_log.csv`，配对差 `paired_differences.csv`，各比较 `runs/compare_*`，消融 `runs/ablation_retrieval/`）。

### 4.1 基线（known/dev，504 分子）

| 方法 | MRR@25 | CI95 | Top1 | Top5 |
|---|---:|---|---:|---:|
| retrieval（默认参数） | 0.7695 | [0.738, 0.800] | 0.671 | 0.897 |
| legacy_baseline | 0.7714 | [0.741, 0.801] | 0.673 | 0.895 |
| legacy_consensus | 0.7705 | [0.739, 0.801] | 0.673 | 0.897 |
| legacy_improved（enhanced） | 0.7669 | [0.736, 0.797] | 0.667 | 0.895 |
| legacy_hybrid | 0.7842 | [0.756, 0.814] | 0.673 | 0.937 |

配对差（相对 legacy_consensus）：hybrid +0.0137 [0.0087, 0.0195]；improved −0.0036 [−0.0151, 0.0087]；baseline +0.0010 [−0.0074, 0.0096]。retrieval 与 consensus 的唯一差异来自 F3 的预筛下限；`prefilter_floor=false` 时两者 504/504 名次一致（有测试）。seed 11 数据集上 consensus 0.7680、hybrid 0.7810，排序关系相同。

### 4.2 泄漏演示（NP 源协议，500 分子）

保留跨源副本 0.9242，去除后 0.5956；差 +0.329 [0.290, 0.368]。真结构在库质量窗内的比例从 0.954 降至 0.732：合成数据中约 22% 的 NP 分子仅靠副本“已知”。该比例由合成参数决定，不能外推。

### 4.3 未知结构代理与合成测试集

- unknown/dev（589 分子）：纯库检索按构造为 0；hybrid 0.2734 [0.260, 0.287]，Top1 为 0（`blend` 总把库首位放第一，而库中已无真结构）。
- 合成测试集（400 分子，各半）：baseline 0.4232，consensus 0.4267，hybrid 0.5558；hybrid−consensus +0.129 [0.113, 0.146]。分组：已知 0.858，新颖 0.253，新颖类贡献总损失的 84%。

### 4.4 单因素消融（retrieval，dev 选择 → holdout 确认）

见 `runs/ablation_retrieval/ablation_delta.png`。dev 上相对基线（0.7695）：`adducts=extended` +0.0101、`mz_power=0` +0.0081、`bin_width=1.0` +0.0042、`ppm=10` +0.0016；`ppm=100` −0.0327、`bin_width=0.01` −0.0255、`intensity_power=0.25` −0.0170；`max_peaks` 与 `tie_break` 无变化。只有 dev 最优的 `adducts=extended` 在 holdout 上确认一次：0.7526 → 0.7701，配对差 +0.0175 [0.0079, 0.0286]。该收益来自合成数据中刻意加入的未收录加合物写法。

### 4.5 确定性模式

hybrid 确定性模式：known/dev 完整列表变化 21/504、首位 0；合成测试 27/400、首位 1；MRR 差分别为 +0.0001 [−0.0003, 0.0007]、−0.0004 [−0.0011, 0.0001]。确定性模式主要用于可复现性，不预期带来分数变化。

### 4.6 神经管线冒烟

`casmi_ml.experiment prepare` + `train --architecture mlp`（3 epoch，约 18 秒）在合成数据上跑通，dev MRR 0.427。只说明代码路径可运行；未运行 `evaluate`/`guard`/打包，也没有为 `casmi_exp` 接入冻结神经配方。

## 5. 未验证项

1. 所有真实数据结论：没有比赛数据，`real_*.json` 模板未运行。
2. F1 副本、F4 加合物写法在真实数据中的规模。
3. F2 是否解释 Kaggle 与本地的排序差异；确定性模式未在 Kaggle 运行。
4. Kaggle 打分的结构匹配规则。
5. 神经模型（MLP/残差/路由）未纳入统一入口评估。
6. 大规模真实 `train.parquet` 下 `casmi_exp.data.build` 的耗时和内存（流式两遍扫描，理论上可行，未实测）。

## 6. 可直接运行的命令

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-ml.txt matplotlib
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 .venv/bin/python -m unittest discover -s tests
.venv/bin/python -m casmi_exp synth --out data_synthetic --molecules 6000 --test-molecules 400 --decoys 3000
.venv/bin/python -m casmi_exp synth --seed 11 --out data_synthetic_s11 --molecules 6000 --test-molecules 400 --decoys 3000
.venv/bin/python -m casmi_exp suite configs/exp/suite_synthetic.json --output-root artifacts/exp_runs/suite_rerun
.venv/bin/python -m casmi_exp run --config configs/exp/synthetic_known.json --set method.name=legacy_hybrid --set method.params.deterministic=true
.venv/bin/python -m casmi_exp ablate --config configs/exp/ablation_retrieval.json
```

有真实数据后（需要 Kaggle 凭据下载，见根 README）：

```bash
.venv/bin/python -m casmi_exp audit-copies --train data/train.parquet
.venv/bin/python -m casmi_exp audit-keys --train data/train.parquet
.venv/bin/python -m casmi_exp run --config configs/exp/real_np_known.json
.venv/bin/python -m casmi_exp run --config configs/exp/real_np_known.json --set protocol.exclude_identical_copies=false --label real_np_copies_kept
.venv/bin/python -m casmi_exp ablate --config configs/exp/ablation_retrieval.json --set data.train=data/train.parquet --set data.external_structures=external/coconut_structures.parquet --label real_retrieval
.venv/bin/python improved.py --data-dir data --validation --exclude-copies
```

## 7. 后续实验清单（按优先级）

1. **真实数据审计（低成本）**：`audit-copies`、`audit-keys`，统计 train/test 中不在 `ADDUCT_MASS` 的加合物写法占比。决定 F1、F4 是否值得继续。
2. **重算已知谱基线**：用 `real_np_known.json`（去副本）重跑四个历史方法，替换“0.90”这一参考值；同时保留不去副本的结果作对照。
3. **确定性模式平台核对**：本地与 Kaggle 各跑一次 `deterministic=True`，逐行比较 400 个可见排名；一致后再讨论默认开启。
4. **加合物解析**：真实 known/unknown dev 上评估 `adducts=extended`，在新的未看过分子上确认；若有效，再移植到 `hybrid.py` 的可选参数。
5. **真实数据单因素消融**：只把合成数据中的方向当作候选（`mz_power=0`、`bin_width=1.0`、`ppm=10`），必须在真实 dev 上重新选择、在新 holdout 上确认一次。
6. **误差分组驱动**：按真实数据 `loss_share` 最大的分组排优先级（预计为新颖结构/质量窗内无真结构，这一点需要验证）。
7. **接入神经配方**：为 `casmi_exp` 增加读取冻结 `casmi_ml` checkpoint 的方法包装，使神经路线与检索路线在同一协议、同一误差分组下比较。
8. **验证分布对齐**：known 协议中查询谱数按可见测试分布（1–9，均值约 3）抽样，与固定比例对照。
