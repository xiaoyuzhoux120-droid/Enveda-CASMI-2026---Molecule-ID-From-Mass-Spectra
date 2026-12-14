# 实验日志（casmi_exp，2026-12-14）

机器可读日志：`reports/exp_20261214_synthetic/runs/experiment_log.csv`（每次运行一行：配置哈希、git 提交、数据类型、指标、CI、耗时）。
下表所有运行均为 **合成数据**（`data_kind=synthetic`），代码提交 `9ff2166`，工作区干净（`git_dirty=False`）。环境：Python 3.12，numpy 2.5.5，pandas 3.1.2，rdkit 2026.09.3，scikit-learn 1.9.1，torch 2.15.0（CPU），4 核。

| 时间 (UTC) | 命令 | 结果 | 备注 |
|---|---|---|---|
| 04:3x | `uv venv ...; uv pip install ...`；`python -m unittest discover -s tests` | 30 项 OK（1 skipped） | 修改前基线 |
| 04:43 | `python -m casmi_exp synth --out data_synthetic --molecules 6000 --test-molecules 400 --decoys 3000` | 23,188 条谱；22 s | seed 7 |
| 04:46 | `python -m casmi_exp synth --seed 11 --out data_synthetic_s11 ...` | 同规模 | 数据随机性检验 |
| 04:4x | `python improved.py --data-dir data_synthetic --validation [--exclude-copies]` | enhanced dev 0.9106 → 0.5487；holdout 0.9378 → 0.6424 | 历史脚本在合成数据上直接跑通；F1 机制复现 |
| 04:5x | 发现 retrieval 与 legacy_consensus 有 14/504 名次差异 | 平局规则 + F3 预筛下限 | 加 `tie_break=key` 默认、`prefilter_floor`，之后 0/504 差异 |
| 04:5x | 历史方法确定性测试：打乱库与 COCONUT 行序 | baseline/hybrid 不变；improved 变化 | improved 增加内容级平局规则后不变 |
| 05:0x | `python -m casmi_ml.experiment prepare/train --architecture mlp --seconds 120`（合成，3 epoch） | 18 s；dev MRR 0.427 | 神经路径冒烟，产物在 scratchpad，未提交 |
| 05:1x | `python -m casmi_exp suite configs/exp/suite_synthetic.json` | 33 次运行，2 分 02 秒 | 最终版；与前两次运行逐数值一致 |
| 05:1x | `python -m casmi_exp paired --suite-runs ... --output reports/exp_20261214_synthetic/paired_differences.csv ...` | 见 CSV | 11 组配对差 |
| 05:1x | `python -m unittest discover -s tests` | 42 项 OK（1 skipped） | 含新增 12 项 |

关键数值（详见 `docs/EXPERIMENT_PIPELINE_20261214.md` 第 4 节）：known/dev consensus 0.7705、hybrid 0.7842（配对差 +0.0137 [0.0087, 0.0195]）；NP 协议副本保留/去除 0.9242/0.5956；unknown hybrid 0.2734；合成测试 hybrid 0.5558；消融 `adducts=extended` holdout +0.0175 [0.0079, 0.0286]。

未运行：任何真实数据实验（无数据、无凭据）；任何 Kaggle 操作。

## 第二轮（2026-12-14，全部合成数据）

| 时间 (UTC) | 命令 | 结果 | 说明 |
|---|---|---|---|
| 05:2x | `python -m casmi_exp neural-smoke` | 3 epoch，dev MRR 0.4276/0.4278/0.4155；ckpt sha256 9df807c2… | 合成冒烟 checkpoint（artifacts/，不入库） |
| 05:3x | 隔离检查：`split=train` 查询 | 报错：176/200 分子落在训练切分 | 守卫有效 |
| 05:39 | `python -m casmi_exp suite configs/exp/suite_neural_smoke.json`（提交 614ba57，干净） | known holdout：retrieval 0.7640 / legacy_hybrid 0.7843 / neural_selection 0.7745 / neural_deployment 0.7686；unknown：legacy_hybrid 0.2736 / neural 0.3412 | 同一查询集哈希；32 s |
| 05:40 | `python -m casmi_exp real-audit --data-dir data_synthetic ... --synthetic-smoke --recipe ...`（614ba57，干净） | NP 副本泄漏 +0.311 [0.255, 0.368]；确定性 known 15/200 列表变化、top1 0；unknown 23/200、top1 2 | 67 s；`reports/audit/synthetic/audit_20261214T054018Z` |
| 05:4x | `python -m unittest discover -s tests` | 68 项 OK（skipped=1：`No prepared data`） | 新增 25 项 |

两次干净重跑与提交前 scratchpad 运行数值逐位一致。未运行任何真实数据实验或 Kaggle 操作。

## 第三轮（2026-12-14，围绕 0.495 FRP5；无真实数据、无 Kaggle 访问）

| 时间 (UTC) | 命令 / 动作 | 结果 | 说明 |
|---|---|---|---|
| 08:2x | `curl` Kaggle API（只读，列比赛文件） | 401 Unauthenticated | 容器中无令牌；未请求凭据 |
| 08:28 | `python kaggle_frp5/extract_baseline.py` | 39 cells / 20 code；notebook sha256 9e1e1cfd… | 来自 me8ldr 9244d7e 的 analog notebook，去掉末尾 2 个 cell |
| 09:3x | `python -m unittest tests.test_frp5_overlay` | baseline 预设与原 cell 27 逐字节一致；确认两处缺陷（质量不符的提升；同一结构换写法造成重复，会触发 cell 38 断言） | 手工小样本 |
| 09:4x | 合成压力测试（20 万参考谱、8.5 万个候选对） | cosine 4.2 s；加权熵 7.6 s；RSS 约 540 MB | 合成，只用于评估耗时 |
| 09:5x | `python kaggle_frp5/overlay_decision.py` | 加权熵 TAU 0.65/0.70 在三项比率上都不差于当前设置 | 输入为 me8ldr 的真实数据离线校准 JSON |
| 10:0x | `python -m unittest discover -s tests` | 83 项 OK（skipped=1） | |

后台静态审查（层审查报告）：F1 cell 38 会把任何层失败变成整次运行失败（已核对第 40–49 行）；F2–F5 见报告。
未运行：任何真实数据实验、Kaggle 运行或提交。

## 第四轮（2026-12-14，UTC）

| 时间 | 命令 | 结果 | 备注 |
|---|---|---|---|
| 16:xx | `python -m unittest tests.test_frp5_cell_patches` | 真实 cell 22 源码：原版输出 `CCO;CCN;OCC`（cell 38 重复断言失败），F2 开启后为 `CCO;CCN`；F4 开启后补出 `GLUCOSE;FRUCTOSE`；开关关闭时逐字节一致；cell 21 F3 复现 | 手工小样本 |
| 17:xx | RDKit 核对守卫质量 | `C[NH+](C)C` 旧质量 60.0808 vs 中性 59.0735（同 IK14）→ 改为去电荷最大片段质量 | |
| 17:3x | `python kaggle_frp5/build_variants.py` | 新变体 `cell22fix_resilient`（改 cell 22, 38）；校准 notebook 加 cell 4 | |
| 17:3x | `python -m unittest discover -s tests` | 93 项 OK（skipped=1） | |

未运行：任何真实数据实验、Kaggle 运行或提交。`adduct_mass_calibration.py` 只在手工 train 上测过。
